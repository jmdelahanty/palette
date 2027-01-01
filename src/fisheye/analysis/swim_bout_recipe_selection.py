"""A selection per bout-segmentation recipe, beside the default swim-bout run.

``analysis/swim_bout_runs`` has one default run, named by ``latest`` and
``latest_complete`` and handed out by the ordinary readers.  A run made by
another recipe (a ``megabouts_trajectory`` run) is never that run.  This
module records, per recipe, which run is that recipe's current one, in one
attribute of the parent group, and resolves a recipe to its run.

It is a selection, not an authority: it says which run a recipe's consumers
should read today and claims no review.  It never touches ``latest``,
``latest_complete`` or ``authoritative_run``, the selected run stays
``stage_selector_eligible=false``, and resolving a recipe never falls back to
the default run.  The map is not part of any ``selection_snapshot``.

Writers call ``select_megabouts_run_for_recipe`` while they hold the
archive's publication lock (the swim-bout materializer does).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import zarr

from fisheye.analysis.bout_segmentation_recipes import (
    REGISTERED_BOUT_SEGMENTATION_RECIPES,
    MegaboutsTrajectoryBoutRecipe,
    SpeedPeakEventBoutRecipe,
    bout_segmentation_recipe_identity,
    registered_bout_segmentation_recipe,
)
from fisheye.analysis.megabouts_bout_segmentation import MEGABOUTS_TRAJECTORY_METHOD
from fisheye.analysis.swim_bout_io import (
    SWIM_BOUT_RECIPE_SELECTION_ATTR,
    SwimBoutIOError,
    SwimBoutTables,
    load_exact_selector_ineligible_swim_bout_tables,
    load_swim_bout_tables,
)
from fisheye.shared.zarr_io import open_zarr_root
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    resolve_latest_complete_run_name,
    utc_now_iso,
)

SWIM_BOUT_RECIPE_SELECTION_SCHEMA_ID = "palette.swim_bout_recipe_selection"
SWIM_BOUT_RECIPE_SELECTION_SCHEMA_VERSION = 1
_PAYLOAD_FIELDS = frozenset({"schema_id", "schema_version", "selections"})
_ENTRY_FIELDS = frozenset(
    {"run_name", "recipe_sha256", "detection_method", "selected_at_utc", "selected_by"}
)
_SWIM_BOUT_PARENT = "analysis/swim_bout_runs"


@dataclass(frozen=True)
class SwimBoutRecipeRun:
    """The run a recipe resolves to, and how it must be read."""

    recipe_id: str
    recipe_sha256: str
    run_name: str
    run_path: str
    detection_method: str
    # True for the default (speed-peak) recipe, whose run is the selected one.
    is_default_run: bool


def _json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def recipe_selection_payload_errors(payload: Any) -> list[str]:
    """What is wrong with a stored recipe-selection attribute value."""

    if not isinstance(payload, Mapping):
        return ["recipe selection is not an object"]
    errors: list[str] = []
    if set(payload) != _PAYLOAD_FIELDS:
        errors.append("recipe selection does not have exactly its declared fields")
        return errors
    if payload["schema_id"] != SWIM_BOUT_RECIPE_SELECTION_SCHEMA_ID:
        errors.append("recipe selection has another schema_id")
    if payload["schema_version"] != SWIM_BOUT_RECIPE_SELECTION_SCHEMA_VERSION:
        errors.append("recipe selection has another schema_version")
    selections = payload["selections"]
    if not isinstance(selections, Mapping):
        return errors + ["recipe selection has no selections object"]
    for recipe_id, entry in selections.items():
        if not isinstance(entry, Mapping) or set(entry) != _ENTRY_FIELDS:
            errors.append(f"selection for {recipe_id!r} does not have exactly its declared fields")
            continue
        for name in _ENTRY_FIELDS:
            if not isinstance(entry[name], str) or not entry[name]:
                errors.append(f"selection for {recipe_id!r} has an empty {name}")
        run_name = entry["run_name"]
        if isinstance(run_name, str) and ("/" in run_name or run_name in {".", ".."}):
            errors.append(f"selection for {recipe_id!r} does not name one bare run")
    return errors


def read_recipe_selections(parent: Any) -> dict[str, dict[str, str]]:
    """The validated recipe-to-run map of a swim-bout parent (empty if none)."""

    attrs = dict(getattr(parent, "attrs", {}) or {})
    if SWIM_BOUT_RECIPE_SELECTION_ATTR not in attrs:
        return {}
    payload = _json(attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR])
    errors = recipe_selection_payload_errors(payload)
    if errors:
        raise SwimBoutIOError(
            "Swim-bout recipe selection is not valid: " + "; ".join(errors)
        )
    return {str(recipe_id): dict(entry) for recipe_id, entry in payload["selections"].items()}


def _megabouts_run_recipe(parent: Any, run_name: str) -> MegaboutsTrajectoryBoutRecipe:
    """Require one complete, ineligible Megabouts run and return its recipe."""

    if run_name not in parent:
        raise SwimBoutIOError(f"Swim-bout run {run_name!r} not found.")
    run_group = parent[run_name]
    attrs = _json(dict(run_group.attrs))
    if not is_run_complete_in_parent(parent, run_group, legacy_default=False):
        raise SwimBoutIOError(f"Swim-bout run {run_name!r} is not complete.")
    if attrs.get("stage_selector_eligible") is not False:
        raise SwimBoutIOError(
            f"Swim-bout run {run_name!r} is not a selector-ineligible candidate."
        )
    method = attrs.get("detection_method", attrs.get("method"))
    if method != MEGABOUTS_TRAJECTORY_METHOD:
        raise SwimBoutIOError(
            f"Swim-bout run {run_name!r} was made by {method!r}; only a "
            f"{MEGABOUTS_TRAJECTORY_METHOD} run is selected by recipe."
        )
    identity = attrs.get("bout_segmentation_recipe")
    recipe = (
        REGISTERED_BOUT_SEGMENTATION_RECIPES.get(identity.get("recipe_id"))
        if isinstance(identity, Mapping)
        else None
    )
    if not isinstance(recipe, MegaboutsTrajectoryBoutRecipe) or identity != _json(
        bout_segmentation_recipe_identity(recipe)
    ):
        raise SwimBoutIOError(
            f"Swim-bout run {run_name!r} does not store a registered Megabouts recipe "
            "with exactly its registered record and digest."
        )
    return recipe


def select_megabouts_run_for_recipe(
    parent: Any,
    run_name: str,
    *,
    selected_by: str,
    selected_at_utc: Optional[str] = None,
) -> dict[str, Any]:
    """Make ``run_name`` the current run of the recipe it was made with.

    The run must be complete, selector-ineligible and store exactly a
    registered Megabouts recipe.  The map is rewritten with one attribute
    assignment; the entries of other recipes are carried over unchanged.  The
    caller holds the archive's publication lock.  Returns the stored payload.
    """

    if not isinstance(selected_by, str) or not selected_by:
        raise ValueError("selected_by must name what made the selection.")
    recipe = _megabouts_run_recipe(parent, str(run_name))
    selections = read_recipe_selections(parent)
    selections[recipe.recipe_id] = {
        "run_name": str(run_name),
        "recipe_sha256": recipe.digest,
        "detection_method": MEGABOUTS_TRAJECTORY_METHOD,
        "selected_at_utc": selected_at_utc or utc_now_iso(),
        "selected_by": selected_by,
    }
    payload = {
        "schema_id": SWIM_BOUT_RECIPE_SELECTION_SCHEMA_ID,
        "schema_version": SWIM_BOUT_RECIPE_SELECTION_SCHEMA_VERSION,
        "selections": {name: selections[name] for name in sorted(selections)},
    }
    parent.attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR] = payload
    stored = _json(parent.attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR])
    if stored != payload:
        raise SwimBoutIOError("Swim-bout recipe selection was not persisted as written.")
    return payload


def _resolve_in_parent(parent: Any, recipe_id: str) -> SwimBoutRecipeRun:
    recipe = registered_bout_segmentation_recipe(recipe_id)
    if isinstance(recipe, SpeedPeakEventBoutRecipe):
        # The default recipe's run is the selected run, and only if it was
        # made with the maintained settings; speed runs carry no recipe stamp.
        run_name = resolve_latest_complete_run_name(parent, legacy_default=False)
        if run_name is None:
            raise SwimBoutIOError(
                f"No selected swim-bout run to resolve recipe {recipe_id!r} against."
            )
        from fisheye.analysis.detect_bouts_multi_level import (
            swim_bout_recipe_arguments,
            swim_bout_recorded_settings_mismatches,
        )

        mismatches = swim_bout_recorded_settings_mismatches(
            _json(dict(parent[run_name].attrs)), swim_bout_recipe_arguments()
        )
        if mismatches:
            raise SwimBoutIOError(
                f"The selected swim-bout run {run_name!r} was not made with recipe "
                f"{recipe_id!r}: " + "; ".join(mismatches)
            )
        return SwimBoutRecipeRun(
            recipe_id=recipe.recipe_id,
            recipe_sha256=recipe.digest,
            run_name=str(run_name),
            run_path=f"{_SWIM_BOUT_PARENT}/{run_name}",
            detection_method=recipe.method,
            is_default_run=True,
        )
    entry = read_recipe_selections(parent).get(recipe.recipe_id)
    if entry is None:
        raise SwimBoutIOError(
            f"No swim-bout run is selected for recipe {recipe_id!r} in this recording."
        )
    stored_recipe = _megabouts_run_recipe(parent, entry["run_name"])
    if (
        stored_recipe.recipe_id != recipe.recipe_id
        or entry["recipe_sha256"] != recipe.digest
        or entry["detection_method"] != MEGABOUTS_TRAJECTORY_METHOD
    ):
        raise SwimBoutIOError(
            f"The run selected for recipe {recipe_id!r}, {entry['run_name']!r}, was made "
            f"with {stored_recipe.recipe_id!r} or under another digest."
        )
    return SwimBoutRecipeRun(
        recipe_id=recipe.recipe_id,
        recipe_sha256=recipe.digest,
        run_name=entry["run_name"],
        run_path=f"{_SWIM_BOUT_PARENT}/{entry['run_name']}",
        detection_method=MEGABOUTS_TRAJECTORY_METHOD,
        is_default_run=False,
    )


def _open_direct(zarr_path: str | Path) -> zarr.Group:
    if isinstance(zarr_path, zarr.Group):
        raise TypeError(
            "Recipe resolution takes the archive path; it opens the store itself "
            "without consolidated metadata."
        )
    return open_zarr_root(Path(zarr_path), mode="r", use_consolidated=False)


def resolve_swim_bout_run_for_recipe(
    zarr_path: str | Path, recipe_id: str
) -> SwimBoutRecipeRun:
    """Resolve a registered recipe to its current swim-bout run in a recording.

    The selection is state that changes, so the store is opened here without
    consolidated metadata.  An unknown recipe id raises ``ValueError``; a
    recipe with no selected run, or a selection that no longer names a sound
    run of that recipe, raises ``SwimBoutIOError``.  It never returns the
    default run for another recipe.
    """

    root = _open_direct(zarr_path)
    try:
        parent = root[_SWIM_BOUT_PARENT]
    except KeyError as exc:
        raise SwimBoutIOError("The recording has no swim-bout runs.") from exc
    return _resolve_in_parent(parent, recipe_id)


def load_swim_bout_tables_for_recipe(
    zarr_path: str | Path,
    recipe_id: str,
    *,
    speed_level: Optional[str] = None,
) -> tuple[SwimBoutRecipeRun, SwimBoutTables]:
    """Load the bout tables of a recipe's current run, and say which run it is."""

    root = _open_direct(zarr_path)
    try:
        parent = root[_SWIM_BOUT_PARENT]
    except KeyError as exc:
        raise SwimBoutIOError("The recording has no swim-bout runs.") from exc
    selected = _resolve_in_parent(parent, recipe_id)
    if selected.is_default_run:
        tables = load_swim_bout_tables(root, run_name=selected.run_name, speed_level=speed_level)
    else:
        tables = load_exact_selector_ineligible_swim_bout_tables(
            root,
            run_name=selected.run_name,
            speed_level=speed_level,
            accepted_detection_methods=(MEGABOUTS_TRAJECTORY_METHOD,),
        )
    return selected, tables


__all__ = [
    "SWIM_BOUT_RECIPE_SELECTION_SCHEMA_ID",
    "SWIM_BOUT_RECIPE_SELECTION_SCHEMA_VERSION",
    "SwimBoutRecipeRun",
    "load_swim_bout_tables_for_recipe",
    "read_recipe_selections",
    "recipe_selection_payload_errors",
    "resolve_swim_bout_run_for_recipe",
    "select_megabouts_run_for_recipe",
]
