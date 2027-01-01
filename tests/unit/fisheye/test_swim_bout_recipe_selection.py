"""A selection per bout-segmentation recipe beside the default swim-bout run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.analysis import detect_bouts_multi_level as writer
from fisheye.analysis import swim_bout_recipe_selection as selection
from fisheye.analysis.bout_segmentation_recipes import (
    MEGABOUTS_TRAJECTORY_PROMINENCE_0P1_RECIPE_V1 as LOWERED,
    MEGABOUTS_TRAJECTORY_RECIPE_V1 as DEFAULTS,
    SPEED_PEAK_EVENT_RECIPE_V1 as SPEED,
)
from fisheye.analysis.swim_bout_io import (
    SPEED_DETECTION_METHODS,
    SWIM_BOUT_RECIPE_SELECTION_ATTR,
    SwimBoutIOError,
    list_swim_bout_run_versions,
    load_exact_selector_ineligible_default_swim_bout_tables,
    load_exact_selector_ineligible_swim_bout_events,
    resolve_swim_bout_candidate,
)
from fisheye.analysis_workflows import core_authority_roster
from fisheye.analysis_workflows.materializers import swim_bouts as materializer
from tests.unit.fisheye.test_detect_bouts_megabouts_trajectory import (
    _archive,
    _real_runtime,
)

PARENT = "analysis/swim_bout_runs"


def _publish(zarr_path: Path, scratch: Path, runtime, run_name: str, recipe_id: str, **kwargs) -> dict:
    arguments = [
        "--track-kinematics-run", "tk_1", "--track-id", "0",
        "--method", "megabouts_trajectory", "--bout-segmentation-recipe-id", recipe_id,
    ]
    if runtime.source_repo is not None:
        arguments += ["--megabouts-repo", runtime.source_repo]
    return materializer.materialize_swim_bouts(
        zarr_path, scratch_root=scratch, run_name=run_name, writer_arguments=arguments,
        promote=False, copy_backend="python", apply=True, **kwargs,
    )


def _speed_run(zarr_path: Path, run_name: str, *extra: str) -> None:
    arguments = [str(zarr_path), "--run-name", run_name, "--track-kinematics-run", "tk_1"]
    assert writer.main([*arguments, *writer.swim_bout_recipe_arguments(), *extra]) == 0


def _parent(zarr_path: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(zarr_path), mode=mode, use_consolidated=False)[PARENT]


def test_speed_methods_are_the_writers_methods_without_megabouts() -> None:
    assert set(SPEED_DETECTION_METHODS) == set(writer.DETECTION_METHODS) - {"megabouts_trajectory"}


def test_the_selection_attribute_is_not_a_default_selector_or_a_snapshot_field() -> None:
    assert SWIM_BOUT_RECIPE_SELECTION_ATTR not in materializer._SELECTOR_ATTRS
    assert SWIM_BOUT_RECIPE_SELECTION_ATTR not in core_authority_roster._BOUT_SELECTION_SNAPSHOT_FIELDS
    assert not SWIM_BOUT_RECIPE_SELECTION_ATTR.startswith("latest")


def test_a_published_megabouts_run_becomes_its_recipes_run_and_nothing_else_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    _speed_run(zarr_path, "speed")
    selectors = {"latest": "speed", "latest_complete": "speed"}

    # Published without the selection step: a candidate nothing resolves to.
    _publish(zarr_path, tmp_path / "s0", runtime, "megabouts_a", DEFAULTS.recipe_id)
    assert SWIM_BOUT_RECIPE_SELECTION_ATTR not in _parent(zarr_path).attrs
    with pytest.raises(SwimBoutIOError, match="No swim-bout run is selected for recipe"):
        selection.resolve_swim_bout_run_for_recipe(zarr_path, DEFAULTS.recipe_id)

    result = _publish(
        zarr_path, tmp_path / "s1", runtime, "megabouts_b", DEFAULTS.recipe_id,
        select_for_recipe=True,
    )
    assert result["status"] == "complete" and result["plan"]["select_for_recipe"] is True
    parent = _parent(zarr_path)
    assert {name: parent.attrs[name] for name in selectors} == selectors
    payload = json.loads(json.dumps(parent.attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR]))
    assert selection.recipe_selection_payload_errors(payload) == []
    assert set(payload["selections"]) == {DEFAULTS.recipe_id}
    entry = payload["selections"][DEFAULTS.recipe_id]
    assert entry["run_name"] == "megabouts_b" and entry["recipe_sha256"] == DEFAULTS.digest
    assert entry["detection_method"] == "megabouts_trajectory"
    assert entry["selected_by"] == "fisheye.analysis_workflows.materializers.swim_bouts"
    assert parent["megabouts_b"].attrs["stage_selector_eligible"] is False
    # The consolidated view holds the same selection.
    consolidated = zarr.open_group(str(zarr_path), mode="r", use_consolidated=True)[PARENT]
    assert json.loads(json.dumps(consolidated.attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR])) == payload

    resolved = selection.resolve_swim_bout_run_for_recipe(zarr_path, DEFAULTS.recipe_id)
    assert (resolved.run_name, resolved.recipe_sha256, resolved.is_default_run) == (
        "megabouts_b", DEFAULTS.digest, False,
    )
    selected, tables = selection.load_swim_bout_tables_for_recipe(zarr_path, DEFAULTS.recipe_id)
    assert selected == resolved and tables.run_name == "megabouts_b"
    np.testing.assert_array_equal(
        np.asarray(tables.bouts)["start_frame"],
        parent["megabouts_b/megabouts_segments/onset_frame"][:],
    )
    # Ordinary readers and the default recipe still get the speed run.
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    assert resolve_swim_bout_candidate(root).run_name == "speed"
    default = selection.resolve_swim_bout_run_for_recipe(zarr_path, SPEED.recipe_id)
    assert (default.run_name, default.is_default_run, default.detection_method) == (
        "speed", True, "peak_event",
    )
    _, speed_tables = selection.load_swim_bout_tables_for_recipe(zarr_path, SPEED.recipe_id)
    assert speed_tables.run_name == "speed"
    # The listing says which run each recipe's selection names.
    assert {
        version.run_name: version.selected_for_recipe
        for version in list_swim_bout_run_versions(zarr_path)
    } == {"speed": None, "megabouts_a": None, "megabouts_b": DEFAULTS.recipe_id}

    # Another recipe is selected beside it; a newer run of the first replaces only its own entry.
    _publish(zarr_path, tmp_path / "s2", runtime, "megabouts_low", LOWERED.recipe_id, select_for_recipe=True)
    _publish(zarr_path, tmp_path / "s3", runtime, "megabouts_c", DEFAULTS.recipe_id, select_for_recipe=True)
    after = selection.read_recipe_selections(_parent(zarr_path))
    assert {recipe: value["run_name"] for recipe, value in after.items()} == {
        DEFAULTS.recipe_id: "megabouts_c", LOWERED.recipe_id: "megabouts_low",
    }
    assert selection.resolve_swim_bout_run_for_recipe(zarr_path, LOWERED.recipe_id).run_name == "megabouts_low"
    final = _parent(zarr_path)
    assert {name: final.attrs[name] for name in selectors} == selectors

    # A later default publication leaves the recipe selections alone.
    speed_arguments = ["--track-kinematics-run", "tk_1", "--track-id", "0", *writer.swim_bout_recipe_arguments()]
    materializer.materialize_swim_bouts(
        zarr_path, scratch_root=tmp_path / "s4", run_name="speed_2",
        writer_arguments=speed_arguments, copy_backend="python", apply=True,
    )
    promoted = _parent(zarr_path)
    assert promoted.attrs["latest"] == promoted.attrs["latest_complete"] == "speed_2"
    assert selection.read_recipe_selections(promoted) == after
    assert selection.resolve_swim_bout_run_for_recipe(zarr_path, SPEED.recipe_id).run_name == "speed_2"


def test_candidate_readers_refuse_a_megabouts_run_unless_the_method_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    _publish(zarr_path, tmp_path / "s", runtime, "megabouts_a", DEFAULTS.recipe_id)
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    for reader in (
        load_exact_selector_ineligible_default_swim_bout_tables,
        load_exact_selector_ineligible_swim_bout_events,
    ):
        with pytest.raises(SwimBoutIOError, match="this read accepts threshold, peak, peak_event"):
            reader(root, run_name="megabouts_a")
        accepted = reader(
            root, run_name="megabouts_a", accepted_detection_methods=("megabouts_trajectory",)
        )
        assert np.isnan(np.asarray(accepted.bouts)["peak_time_s"]).all()
    for bad in ((), ["megabouts_trajectory"], ("",), "megabouts_trajectory"):
        with pytest.raises(TypeError, match="accepted_detection_methods"):
            load_exact_selector_ineligible_default_swim_bout_tables(
                root, run_name="megabouts_a", accepted_detection_methods=bad  # type: ignore[arg-type]
            )


def test_resolution_fails_closed_and_never_falls_back_to_the_default_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    with pytest.raises(SwimBoutIOError, match="has no swim-bout runs"):
        selection.resolve_swim_bout_run_for_recipe(zarr_path, DEFAULTS.recipe_id)
    _speed_run(zarr_path, "speed")
    _publish(zarr_path, tmp_path / "s1", runtime, "megabouts_a", DEFAULTS.recipe_id, select_for_recipe=True)
    _publish(zarr_path, tmp_path / "s2", runtime, "megabouts_low", LOWERED.recipe_id)
    sound = json.loads(json.dumps(_parent(zarr_path).attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR]))

    with pytest.raises(ValueError, match="Unknown bout-segmentation recipe"):
        selection.resolve_swim_bout_run_for_recipe(zarr_path, "megabouts_trajectory_segmentation.v9")
    with pytest.raises(SwimBoutIOError, match="No swim-bout run is selected for recipe"):
        selection.resolve_swim_bout_run_for_recipe(zarr_path, LOWERED.recipe_id)
    with pytest.raises(TypeError, match="takes the archive path"):
        selection.resolve_swim_bout_run_for_recipe(  # type: ignore[arg-type]
            zarr.open_group(str(zarr_path), mode="r"), DEFAULTS.recipe_id
        )

    def _resolve_with(payload: object) -> None:
        parent = _parent(zarr_path, mode="a")
        parent.attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR] = payload
        try:
            selection.resolve_swim_bout_run_for_recipe(zarr_path, DEFAULTS.recipe_id)
        finally:
            parent.attrs[SWIM_BOUT_RECIPE_SELECTION_ATTR] = sound

    entry = sound["selections"][DEFAULTS.recipe_id]

    def _with_entry(**changes: object) -> dict:
        return {**sound, "selections": {DEFAULTS.recipe_id: {**entry, **changes}}}

    # The entry names a run of another recipe, the speed run, or no run.
    with pytest.raises(SwimBoutIOError, match="was made with"):
        _resolve_with(_with_entry(run_name="megabouts_low"))
    with pytest.raises(SwimBoutIOError, match="not a selector-ineligible candidate"):
        _resolve_with(_with_entry(run_name="speed"))
    with pytest.raises(SwimBoutIOError, match="not found"):
        _resolve_with(_with_entry(run_name="gone"))
    with pytest.raises(SwimBoutIOError, match="under another digest"):
        _resolve_with(_with_entry(recipe_sha256=LOWERED.digest))
    # A map that is not exactly the declared grammar.
    for broken in (
        {**sound, "extra": 1},
        {**sound, "schema_version": 2},
        {**sound, "selections": {DEFAULTS.recipe_id: {**entry, "note": "x"}}},
        _with_entry(run_name="analysis/swim_bout_runs/megabouts_a"),
        "megabouts_a",
    ):
        with pytest.raises(SwimBoutIOError, match="recipe selection is not valid"):
            _resolve_with(broken)
    assert selection.resolve_swim_bout_run_for_recipe(zarr_path, DEFAULTS.recipe_id).run_name == "megabouts_a"

    # The selected run's stored recipe is edited after selection.
    run = _parent(zarr_path, mode="a")["megabouts_a"]
    identity = json.loads(json.dumps(run.attrs["bout_segmentation_recipe"]))
    edited = json.loads(json.dumps(identity))
    edited["record"]["segmentation"]["peak_prominence"] = 0.05
    run.attrs["bout_segmentation_recipe"] = edited
    with pytest.raises(SwimBoutIOError, match="exactly its registered record and digest"):
        selection.resolve_swim_bout_run_for_recipe(zarr_path, DEFAULTS.recipe_id)
    run.attrs["bout_segmentation_recipe"] = identity

    # The default recipe resolves only to a selected run made with its settings.
    _speed_run(zarr_path, "speed_other", "--min-peak-prominence-mm-s", "9.0")
    with pytest.raises(SwimBoutIOError, match="was not made with recipe"):
        selection.resolve_swim_bout_run_for_recipe(zarr_path, SPEED.recipe_id)


def test_selection_requests_that_make_no_sense_are_refused_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr_path = _archive(tmp_path, monkeypatch)
    megabouts = ["--track-kinematics-run", "tk_1", "--method", "megabouts_trajectory"]
    speed = ["--track-kinematics-run", "tk_1"]
    scratch = tmp_path / "scratch"
    for arguments, promote in ((megabouts, True), (speed, False), (speed, True)):
        with pytest.raises(ValueError):
            materializer.materialize_swim_bouts(
                zarr_path, scratch_root=scratch, run_name="x", writer_arguments=arguments,
                promote=promote, select_for_recipe=True, copy_backend="python", apply=True,
            )
    with pytest.raises(ValueError, match="applies to a megabouts_trajectory run"):
        materializer.main(
            [str(zarr_path), "--run-name", "x", "--scratch-root", str(scratch), "--selector-ineligible",
             "--select-for-recipe", "--copy-backend", "python", "--apply", "--", *speed]
        )
    assert not scratch.exists()
    assert PARENT not in zarr.open_group(str(zarr_path), mode="r")


def test_a_run_a_recipe_selection_names_is_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    _publish(zarr_path, tmp_path / "s1", runtime, "megabouts_a", DEFAULTS.recipe_id, select_for_recipe=True)
    before = json.loads(json.dumps(dict(_parent(zarr_path)["megabouts_a"].attrs)))
    with pytest.raises(ValueError, match="selected run of recipe megabouts_trajectory_segmentation.v1"):
        writer.detect_and_save_bouts(
            zarr_path, "megabouts_a", track_kinematics_run="tk_1", method="megabouts_trajectory",
            min_gap_duration_s=None, megabouts_runtime=runtime, overwrite=True,
        )
    with pytest.raises(ValueError, match="selected run of recipe"):
        writer.detect_and_save_bouts(
            zarr_path, "megabouts_a", track_kinematics_run="tk_1", method="peak_event", overwrite=True,
        )
    assert json.loads(json.dumps(dict(_parent(zarr_path)["megabouts_a"].attrs))) == before
    assert selection.resolve_swim_bout_run_for_recipe(zarr_path, DEFAULTS.recipe_id).run_name == "megabouts_a"


def test_only_a_sound_megabouts_candidate_can_be_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _real_runtime()
    zarr_path = _archive(tmp_path, monkeypatch)
    _speed_run(zarr_path, "speed")
    _publish(zarr_path, tmp_path / "s1", runtime, "megabouts_a", DEFAULTS.recipe_id)
    parent = _parent(zarr_path, mode="a")
    with pytest.raises(SwimBoutIOError, match="not a selector-ineligible candidate"):
        selection.select_megabouts_run_for_recipe(parent, "speed", selected_by="test")
    with pytest.raises(SwimBoutIOError, match="not found"):
        selection.select_megabouts_run_for_recipe(parent, "gone", selected_by="test")
    with pytest.raises(ValueError, match="selected_by"):
        selection.select_megabouts_run_for_recipe(parent, "megabouts_a", selected_by="")
    assert SWIM_BOUT_RECIPE_SELECTION_ATTR not in parent.attrs
    payload = selection.select_megabouts_run_for_recipe(
        parent, "megabouts_a", selected_by="test", selected_at_utc="2026-12-25T00:00:00Z"
    )
    assert payload["selections"][DEFAULTS.recipe_id] == {
        "run_name": "megabouts_a",
        "recipe_sha256": DEFAULTS.digest,
        "detection_method": "megabouts_trajectory",
        "selected_at_utc": "2026-12-25T00:00:00Z",
        "selected_by": "test",
    }
