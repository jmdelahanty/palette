"""Review coverage does not wait for rows that no labeling task can cover.

A mask run may hold rows whose crop pixels have no named format: named by its
seed, or, for a run that was never seeded, by its crop run alone. The task
builder leaves them out of every task, so without this rule a part of such a
run could never be approved through the labeling app.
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
from fisheye.shared import subject_mask_seed_validity as sv
from fisheye.tune import refined_subject_mask_review as review_mod
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_export_leaves_out_rows_without_named_pixels import (
    HYBRID_REFUSALS,
    _never_seeded_complete,
)
from tests.unit.fisheye.test_labeling_web_routes import _json_request, _running_server
from tests.unit.fisheye.test_partial_task_review import (  # noqa: F401  (fixtures)
    _add_mask_task,
    _mask_scope,
    _mask_target,
    store,
)
from tests.unit.fisheye.test_row_validity_excludes_unnamed_crop_rows import _hybrid_seeded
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
    monkeypatch.setattr(ptr, "unreviewable_rows_for", lambda runtime, *, workflow_kind, fresh=False: frozenset())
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


def _runtime(store_path, run):
    from types import SimpleNamespace

    root = zarr.open_group(str(store_path), mode="r", use_consolidated=False)
    return root, SimpleNamespace(root=root, refined=SimpleNamespace(run_name=run, group=root[
        f"refined_subject_masks_runs/{run}"]))


def test_the_exemption_is_exactly_the_shared_functions_rows(seeded):
    store_path, _labeling, _tasks = seeded
    root, runtime = _runtime(store_path, EDITABLE)
    rows = ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component")
    assert sorted(rows) == list(sv.mask_rows_no_task_offers(root, refined_run=EDITABLE).rows) == sorted(UNNAMED)
    assert ptr.unreviewable_rows_refusal(runtime, workflow_kind="subject_mask_component") is None
    # The editor state, built on every row change, gets the last read ...
    assert ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component") is rows
    # ... and an approval reads again.
    again = ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component", fresh=True)
    assert again == rows and again is not rows


# --- a run that was never seeded: only its crop run names the rows -----------------

OLDER = "refined_older"


def _plan_older(store_path, tmp_path, *extra):
    record, tasks = tmp_path / "older.selection.json", tmp_path / "older.tasks.json"
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli.main([
            "plan-masks", "--source", str(store_path), "--subject-run", "older_001", "--component", "subject_body",
            "--count", str(ROWS), "--no-swim-bouts", "--refined-run", OLDER,
            "--output", str(record), "--tasks-output", str(tasks), *extra,
        ]) == 0
    return json.loads(tasks.read_text())["tasks"]


def _older_review(store_path):
    run = zarr.open_group(str(store_path), mode="r", use_consolidated=False)[f"refined_subject_masks_runs/{OLDER}"]
    return (run.attrs.get("component_review_statuses") or {}).get("subject_body")


@pytest.fixture
def never_seeded(tmp_path):
    """A run that was never seeded, on a crop run with fallback rows, and the builder's two tasks for the body."""

    store_path = _hybrid_seeded(tmp_path)
    _never_seeded_complete(store_path)
    labeling = LabelingStore(tmp_path / "labeling.sqlite")
    labeling.upsert_labeling_user(user_id=USER, status="active")
    tasks = _plan_older(store_path, tmp_path, "--tasks", "2")
    for task in tasks:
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


def test_a_never_seeded_run_is_approved_once_its_tasks_are_and_the_note_names_the_rows(never_seeded):
    """Its seed names no row (it has none); the crop run does, and the builder left them out."""
    store_path, labeling, tasks = never_seeded
    from fisheye.segmentation.subject_mask_seed_validation import rows_without_named_crop_pixels

    root, runtime = _runtime(store_path, OLDER)
    assert rows_without_named_crop_pixels(root, OLDER) == []  # what the coverage asked before
    assert sorted(ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component")) == sorted(UNNAMED)
    assert len(tasks) == 2
    in_tasks = sorted(row for task in tasks for row in task["scope"]["target_roi_indices"])
    assert in_tasks == [row for row in range(ROWS) if row not in UNNAMED]

    # A mask drawn on an excluded row by a tool that reaches any row: nothing
    # is refused for it, because row validity keeps the row out whatever it holds.
    run = root[f"refined_subject_masks_runs/{OLDER}"]
    drawn = np.zeros(run["masks_roi"].shape[2:], dtype=np.uint8)
    drawn[2:6, 2:6] = 1
    review_mod.write_refined_subject_mask_edit(
        store_path, refined_run=OLDER, component_name="subject_body", roi_index=UNNAMED[0], mask=drawn)
    run = zarr.open_group(str(store_path), mode="r", use_consolidated=False)[f"refined_subject_masks_runs/{OLDER}"]
    assert sv.refined_run_row_validity_terms(run, None) is None  # never seeded: no written terms to look at
    validity = sv.refined_run_row_validity(run, None)
    for row in UNNAMED:
        assert not validity[row].any()

    with _running_server(labeling, user=USER) as base:
        for index, task in enumerate(tasks):
            session = labeling.create_session(task_id=task["task_id"], user=USER)
            status, out = _review(base, session.session_id)
            assert status == 200, out
            scope = out["state"]["task_review_scope"]
            assert scope["rows_not_reviewed"] == len(UNNAMED) and scope["rows_in_run"] == ROWS
            assert "rows_not_offered_unknown" not in scope
            last = index == len(tasks) - 1
            assert (scope["rows_awaiting_approval"] == 0) == last
            assert (out["result"]["component_review_status"]["state"] == "approved") == last
    review = _older_review(store_path)
    assert review["state"] == "approved" and review["reviewer"] == USER
    assert review["notes"].endswith(
        f"{len(UNNAMED)} row(s) not reviewed: crop pixels have no named format: "
        + ", ".join(str(row) for row in UNNAMED))
    # Still so after the approval: the excluded rows are valid on no part.
    run = zarr.open_group(str(store_path), mode="r", use_consolidated=False)[f"refined_subject_masks_runs/{OLDER}"]
    assert not sv.refined_run_row_validity(run, None)[UNNAMED].any()


def test_an_approval_reads_the_rows_again_when_the_crop_run_changed_during_the_session(never_seeded):
    """A row that became a fallback row after the editor state was built is not awaited."""
    store_path, labeling, tasks = never_seeded
    named = sorted(row for task in tasks for row in task["scope"]["target_roi_indices"])
    later = named[-1]
    root, runtime = _runtime(store_path, OLDER)
    before = ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component")
    assert later not in before
    fx.mark_fallback_rows(store_path, [*UNNAMED, later])
    # The editor state still shows the last read; the approval's read has the row.
    assert ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component") is before
    fresh = ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component", fresh=True)
    assert sorted(fresh) == sorted([*UNNAMED, later])
    # And the editor state follows it from then on.
    assert ptr.unreviewable_rows_for(runtime, workflow_kind="subject_mask_component") is fresh


def test_a_run_whose_rows_cannot_be_told_still_opens_and_refuses_only_approval(never_seeded):
    """The crop run's manifest is refused by the reader after the tasks were made."""
    store_path, labeling, tasks = never_seeded
    edit, _unnamed, _text = HYBRID_REFUSALS["run_manifest of another schema, fallback rows"]
    edit(zarr.open_group(str(store_path), mode="r+", use_consolidated=False)[f"crop_runs/{fx.CROP_RUN}"])
    root, _runtime_ = _runtime(store_path, OLDER)
    with pytest.raises(sv.SeedValidityError) as refused:
        sv.mask_rows_no_task_offers(root, refined_run=OLDER)
    reason = str(refused.value)

    with _running_server(labeling, user=USER) as base:
        session = labeling.create_session(task_id=tasks[0]["task_id"], user=USER)
        # The editor opens and says why the count of rows is not known.
        status, nav = _json_request(
            base, f"/api/sessions/{session.session_id}/subject-mask/nav", method="POST", payload={"position": 0})
        assert status == 200, nav
        scope = nav["state"]["task_review_scope"]
        assert scope["rows_not_offered_unknown"] == reason and "rows_not_reviewed" not in scope
        # Approval is refused with the refusal's text, and nothing is recorded.
        status, out = _review(base, session.session_id)
        assert status == 400, out
        assert f"which rows of refined_subject_masks_runs/{OLDER} are in no labeling task cannot be told" in (
            out["details"])
        assert reason in out["details"]
        assert labeling.list_events(task_id=tasks[0]["task_id"], event_type=ptr.SCOPED_REVIEW_EVENT) == []
        # Any other state is still accepted: it claims nothing about any row.
        status, out = _review(base, session.session_id, state="needs_review")
        assert status == 200, out
    assert (_older_review(store_path) or {}).get("state") != "approved"
