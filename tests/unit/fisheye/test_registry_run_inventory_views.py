"""Views over the run inventory and the stage-completion refresh hook."""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console

from fisheye.registry import stage_complete
from fisheye.registry.db import Registry
from fisheye.registry.run_inventory import rescan_dataset
from fisheye.registry.run_inventory.views import (
    NO_COMPLETE_RUN_STATE,
    STAGE_COLUMNS,
)
from fisheye.registry.stage_complete import emit_stage_completion
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template
from tests.unit.fisheye.test_registry_run_inventory import _marked, _register, _zarr


def _processing(registry: Registry, recording: str) -> dict:
    cur = registry.conn.execute(
        "SELECT * FROM recording_processing WHERE recording_id = ?;", (recording,)
    )
    columns = [d[0] for d in cur.description]
    row = cur.fetchone()
    assert row is not None
    return dict(zip(columns, row))


def _registry_with_recording(tmp_path: Path) -> tuple[Registry, Path]:
    zarr_path = _zarr(
        tmp_path / "rec.zarr",
        {
            # selected by latest_complete
            "detect_runs": ({"latest_complete": "d1"}, {"d1": _marked("complete")}),
            # one complete run, no selector
            "keypoints_runs": ({}, {"k1": _marked("complete")}),
            # two complete runs, no selector
            "analysis/swim_bout_runs": ({}, {"b1": _marked("complete"), "b2": _marked("complete")}),
            # runs exist, none complete (strict parent)
            "subject_mask_runs": ({"palette_completion_epoch": 1}, {"m1": _marked("running")}),
            # body frame has no catalog stage; keyed by family
            "analysis/body_frame_runs": ({}, {"bf1": _marked("complete")}),
            # analysis-only family must not appear as a stage column
            "analysis/chaser_relative_frame_runs": ({}, {"c1": _marked("complete")}),
        },
    )
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    _register(registry, "dsA", "recA", zarr_path)
    return registry, zarr_path


def test_processing_view_states_per_stage(tmp_path: Path) -> None:
    registry, _ = _registry_with_recording(tmp_path)
    try:
        before = _processing(registry, "recA")
        assert before["inventory_scan_status"] is None
        assert before["stages_with_complete_run"] == 0
        assert all(before[column] is None for column, _ in STAGE_COLUMNS)

        rescan_dataset(registry, "dsA")
        row = _processing(registry, "recA")
        assert row["dataset_id"] == "dsA"
        assert row["inventory_scan_status"] == "ok"
        assert row["inventory_scanned_utc"]
        assert row["detect"] == "d1"
        assert row["keypoints"] == "k1 (complete, not selected)"
        assert row["swim_bouts"] == "2 complete runs, none selected"
        assert row["subject_masks"] == NO_COMPLETE_RUN_STATE
        assert row["body_frame"] == "bf1 (complete, not selected)"
        assert row["refined_detect"] is None
        assert row["stages_with_complete_run"] == 4  # detect, keypoints, swim_bouts, body_frame
    finally:
        registry.close()


def test_stage_runs_view_lists_every_family_of_the_acquisition_dataset(tmp_path: Path) -> None:
    registry, _ = _registry_with_recording(tmp_path)
    try:
        rescan_dataset(registry, "dsA")
        rows = registry.conn.execute(
            "SELECT family_path, stage_key, selected_run, complete_run_count "
            "FROM recording_stage_runs WHERE recording_id = 'recA';"
        ).fetchall()
        by_family = {r[0]: r for r in rows}
        assert by_family["detect_runs"][1:] == ("detect", "d1", 1)
        assert by_family["analysis/body_frame_runs"][1] == "body_frame"
        assert by_family["analysis/chaser_relative_frame_runs"][1] is None
        assert by_family["subject_mask_runs"][3] == 0
    finally:
        registry.close()


def _emit(registry: Registry, console: Console | None = None) -> bool:
    return emit_stage_completion(
        None,
        Path("/unused.zarr"),
        step_name="detect",
        status="missing",
        source="unit_test",
        registry=registry,
        auto_registry_from_env=False,
        upsert_dataset_row=False,
        metadata=type("Metadata", (), {"dataset_id": "dsA", "recording_id": "recA"})(),
        upsert_step_status_fn=lambda *args, **kwargs: None,
        invalidate_steps_fn=lambda *args, **kwargs: {},
        console=console,
    )


def test_stage_completion_refreshes_the_dataset_inventory(tmp_path: Path) -> None:
    registry, _ = _registry_with_recording(tmp_path)
    try:
        assert _emit(registry) is True
        assert _processing(registry, "recA")["detect"] == "d1"
    finally:
        registry.close()


def test_inventory_failure_never_fails_stage_completion_and_keeps_prior_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    registry, _ = _registry_with_recording(tmp_path)
    try:
        rescan_dataset(registry, "dsA")
        before = _processing(registry, "recA")

        def _boom(*_args, **_kwargs):
            raise OSError("metadata unreadable")

        monkeypatch.setattr("fisheye.registry.run_inventory.rescan_dataset", _boom)
        console = Console(record=True, width=200)
        assert _emit(registry, console) is True
        assert "run inventory was not refreshed for dsA" in console.export_text()
        assert _processing(registry, "recA") == before

        # Without a console the failure is still logged, never silent.
        caplog.clear()
        with caplog.at_level("WARNING", logger="fisheye.registry.stage_complete"):
            assert _emit(registry, None) is True
        assert any("run inventory was not refreshed for dsA" in r.getMessage() for r in caplog.records)
    finally:
        registry.close()


def test_no_refresh_when_registry_writes_are_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, _ = _registry_with_recording(tmp_path)
    try:
        monkeypatch.setenv(REGISTRY_WRITES_DISABLED_ENV, "1")
        assert _emit(registry) is False
        assert _processing(registry, "recA")["inventory_scan_status"] is None
    finally:
        registry.close()


def test_refresh_is_skipped_quietly_before_migration_086() -> None:
    class OldRegistry:
        def _sqlite_object_exists(self, name, object_types=("table", "view")):
            return False

    console = Console(record=True)
    stage_complete._refresh_run_inventory(OldRegistry(), "dsA", console=console)
    assert console.export_text() == ""
