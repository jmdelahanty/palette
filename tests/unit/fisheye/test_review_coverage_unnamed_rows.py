"""Review coverage does not wait for rows that no labeling task can cover.

A seeded mask run may hold rows whose crop pixels have no named format. The
task builder leaves them out of every task, so without this rule a part of
such a run could never be approved through the labeling app.
"""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest
import zarr

from fisheye.labeling import partial_task_review as ptr
from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.selection import __main__ as cli
from fisheye.tune import refined_subject_mask_review as review_mod
from tests.unit.fisheye.test_labeling_web_routes import _json_request, _running_server
from tests.unit.fisheye.test_partial_task_review import (  # noqa: F401  (fixtures)
    _add_mask_task,
    _mask_scope,
    _mask_target,
    store,
)
from tests.unit.fisheye.test_subject_mask_seed_row_naming import (  # noqa: F401  (fixtures)
    ROWS,
    UNNAMED,
    chain_store_with_unnamed_rows,
    world,
)

ZARR = "/data/rec-a_training.zarr"
EDITABLE = "refined_seed_001"
USER = "labeler-a"


# --- the coverage arithmetic ----------------------------------------------------


def _approve(store, task_id, rows, *, unreviewable=()):  # noqa: F811
    return ptr.record_scoped_review(
        store, task_id=task_id, recording_id="rec-a", user="alice", scope=_mask_scope(ZARR, rows),
        target=_mask_target(ZARR), total_rows=5, state="approved", unreviewable_rows=unreviewable,
    )


def test_approval_reaches_the_run_once_every_reviewable_row_is_covered(store):  # noqa: F811
    _add_mask_task(store, "part1", "alice", _mask_scope(ZARR, [0, 2]))
    _add_mask_task(store, "part2", "alice", _mask_scope(ZARR, [4]))
    first = _approve(store, "part1", [0, 2], unreviewable=[1, 3])
    assert (first.rows_awaiting_approval, first.write_run_status) == (1, False)
    last = _approve(store, "part2", [4], unreviewable=[1, 3])
    assert (last.rows_awaiting_approval, last.write_run_status) == (0, True)
    assert last.rows_not_reviewed == (1, 3)
    assert last.payload() == {
        "state": "approved", "rows_in_task": 1, "rows_in_run": 5, "rows_awaiting_approval": 0,
        "run_status_written": True, "rows_not_reviewed": 2,
    }
    assert ptr.approval_note(last, "looks right") == (
        "looks right; approved across 2 tasks covering every reviewable row: part1, part2; "
        "2 row(s) not reviewed: crop pixels have no named format: 1, 3"
    )
    state = ptr.task_review_scope_state(
        store, task_id="part2", recording_id="rec-a", scope=_mask_scope(ZARR, [4]),
        target=_mask_target(ZARR), total_rows=5, unreviewable_rows=[1, 3],
    )
    assert state == {"state": "approved", "rows_in_task": 1, "rows_in_run": 5,
                     "rows_awaiting_approval": 0, "rows_not_reviewed": 2}


def test_without_unreviewable_rows_nothing_changes(store):  # noqa: F811
    """The same two tasks on a run where rows 1 and 3 are ordinary rows: still awaited."""
    _add_mask_task(store, "part1", "alice", _mask_scope(ZARR, [0, 2]))
    _add_mask_task(store, "part2", "alice", _mask_scope(ZARR, [4]))
    _approve(store, "part1", [0, 2])
    last = _approve(store, "part2", [4])
    assert (last.rows_awaiting_approval, last.write_run_status, last.rows_not_reviewed) == (2, False, ())
    assert set(last.payload()) == {
        "state", "rows_in_task", "rows_in_run", "rows_awaiting_approval", "run_status_written"}
    covered = _approve(store, "part2", [1, 3, 4])
    assert ptr.approval_note(covered, None).startswith("approved across 2 tasks covering every row: ")


def test_a_row_out_of_range_or_already_in_a_task_is_not_counted_twice(store):  # noqa: F811
    _add_mask_task(store, "part1", "alice", _mask_scope(ZARR, [0, 1, 2, 4]))
    only = _approve(store, "part1", [0, 1, 2, 4], unreviewable=[1, 3, 9])
    assert (only.rows_awaiting_approval, only.write_run_status) == (0, True)
    assert only.rows_not_reviewed == (1, 3)  # as the store says; row 9 is not a row of the run


def test_other_workflows_and_runtimes_without_a_store_root_exempt_nothing():
    from types import SimpleNamespace

    runtime = SimpleNamespace(root=None, refined=SimpleNamespace(run_name="r"))
    assert ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component") == frozenset()
    assert ptr.unreviewable_rows_for(SimpleNamespace(), workflow_kind="keypoints") == frozenset()


# --- through the editor's routes, on a store seeded through the real chain ------


def _plan(store_path, tmp_path, component):
    record, tasks = tmp_path / f"{component}.selection.json", tmp_path / f"{component}.tasks.json"
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli.main([
            "plan-masks", "--source", str(store_path), "--subject-run", "seed_001", "--component", component,
            "--count", str(ROWS), "--no-swim-bouts", "--refined-run", EDITABLE, "--assignees", USER,
            "--split-empty-seed", "--output", str(record), "--tasks-output", str(tasks),
        ]) == 0
    return json.loads(tasks.read_text())["tasks"]


def _review(base, session_id, state="approved"):
    status, nav = _json_request(
        base, f"/api/sessions/{session_id}/subject-mask/nav", method="POST", payload={"position": 0})
    assert status == 200, nav
    return _json_request(
        base, f"/api/sessions/{session_id}/subject-mask/review-status", method="POST",
        payload={"state": state, "target_token": nav["state"]["target_token"]},
    )


def _component_review(store_path, component):
    run = zarr.open_group(str(store_path), mode="r", use_consolidated=False)[
        f"refined_subject_masks_runs/{EDITABLE}"]
    return (run.attrs.get("component_review_statuses") or {}).get(component)


@pytest.fixture
def seeded(world, tmp_path):  # noqa: F811
    """The chain's store with rows 1 and 3 unnamed, and the builder's tasks for two parts."""

    store_path = chain_store_with_unnamed_rows(world)
    labeling = LabelingStore(tmp_path / "labeling.sqlite")
    labeling.upsert_labeling_user(user_id=USER, status="active")
    tasks = {}
    for component in ("subject_body", "eye_left"):
        tasks[component] = _plan(store_path, tmp_path, component)
        for task in tasks[component]:
            labeling.assign_recording(recording_id=task["recording_id"], assignee_user=USER, assigned_by=USER)
            labeling.upsert_task(
                recording_id=task["recording_id"], task_id=task["task_id"], workflow_kind=task["workflow_kind"],
                run_name=task["run_name"], component_name=task["component_name"], scope=task["scope"],
                zarr_use=task.get("zarr_use"), stage_group=task.get("stage_group"), notes=task.get("notes"),
            )
    try:
        yield store_path, labeling, tasks
    finally:
        labeling.close()


def test_all_tasks_approved_approves_the_run_and_the_note_names_the_unnamed_rows(seeded, monkeypatch):
    store_path, labeling, tasks = seeded
    body = tasks["subject_body"]
    in_tasks = sorted(row for task in body for row in task["scope"]["target_roi_indices"])
    assert in_tasks == [row for row in range(ROWS) if row not in UNNAMED]
    with _running_server(labeling, user=USER) as base:
        for index, task in enumerate(body):
            session = labeling.create_session(task_id=task["task_id"], user=USER)
            status, out = _review(base, session.session_id)
            assert status == 200, out
            scope = out["state"]["task_review_scope"]
            assert scope["rows_not_reviewed"] == len(UNNAMED) and scope["rows_in_run"] == ROWS
            last = index == len(body) - 1
            assert (scope["rows_awaiting_approval"] == 0) == last
            assert (out["result"]["component_review_status"]["state"] == "approved") == last
    review = _component_review(store_path, "subject_body")
    assert review["state"] == "approved" and review["reviewer"] == USER
    assert "covering every reviewable row" in review["notes"]
    assert review["notes"].endswith(
        f"{len(UNNAMED)} row(s) not reviewed: crop pixels have no named format: "
        + ", ".join(str(row) for row in UNNAMED))
    # The other part of the same run is untouched.
    assert (_component_review(store_path, "eye_left") or {}).get("state", "pending") != "approved"


def test_without_the_rule_the_same_run_could_never_be_approved(seeded, monkeypatch):
    """What main does today with the builder's tasks: the two rows are awaited for good."""
    store_path, labeling, tasks = seeded
    monkeypatch.setattr(ptr, "unreviewable_rows_for", lambda runtime, *, workflow_kind: frozenset())
    with _running_server(labeling, user=USER) as base:
        for task in tasks["subject_body"]:
            session = labeling.create_session(task_id=task["task_id"], user=USER)
            status, out = _review(base, session.session_id)
            assert status == 200, out
    assert out["state"]["task_review_scope"]["rows_awaiting_approval"] == len(UNNAMED)
    assert (_component_review(store_path, "subject_body") or {}).get("state", "pending") != "approved"


def test_an_unnamed_row_that_holds_an_edit_refuses_every_approval_and_names_the_row(seeded):
    store_path, labeling, tasks = seeded
    row = UNNAMED[0]
    run = zarr.open_group(str(store_path), mode="r", use_consolidated=False)[
        f"refined_subject_masks_runs/{EDITABLE}"]
    drawn = np.zeros(run["masks_roi"].shape[2:], dtype=np.uint8)
    drawn[2:6, 2:6] = 1
    # A single-row writeback reaches a row the builder offers to nobody.
    review_mod.write_refined_subject_mask_edit(
        store_path, refined_run=EDITABLE, component_name="eye_left", roi_index=row, mask=drawn)
    run = zarr.open_group(str(store_path), mode="r", use_consolidated=False)[
        f"refined_subject_masks_runs/{EDITABLE}"]
    column = list(run.attrs["mask_labels"]).index("eye_left")
    assert bool(run["edit_applied"][row, column])

    with _running_server(labeling, user=USER) as base:
        # Refused for the part that was written and for any other part of the run.
        for component in ("eye_left", "subject_body"):
            for task in tasks[component]:
                session = labeling.create_session(task_id=task["task_id"], user=USER)
                status, out = _review(base, session.session_id)
                assert status == 400, out
                assert f"row(s) {row} of refined_subject_masks_runs/{EDITABLE}" in out["details"]
                assert "crop pixels have no named format" in out["details"]
                # Nothing is recorded: neither the task's own approval nor the run's.
                assert labeling.list_events(task_id=task["task_id"], event_type=ptr.SCOPED_REVIEW_EVENT) == []
        # Any other state is still accepted: it claims nothing about that row.
        session = labeling.create_session(task_id=tasks["subject_body"][0]["task_id"], user=USER)
        status, out = _review(base, session.session_id, state="needs_review")
        assert status == 200, out
    for component in ("eye_left", "subject_body"):
        assert (_component_review(store_path, component) or {}).get("state") != "approved"


def test_the_exemption_is_exactly_the_shared_functions_rows(seeded):
    from fisheye.segmentation.subject_mask_seed_validation import rows_without_named_crop_pixels
    from types import SimpleNamespace

    store_path, _labeling, _tasks = seeded
    root = zarr.open_group(str(store_path), mode="r", use_consolidated=False)
    runtime = SimpleNamespace(root=root, refined=SimpleNamespace(run_name=EDITABLE))
    rows = ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component")
    assert sorted(rows) == rows_without_named_crop_pixels(root, EDITABLE) == sorted(UNNAMED)
    assert ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component") is rows  # kept per run
