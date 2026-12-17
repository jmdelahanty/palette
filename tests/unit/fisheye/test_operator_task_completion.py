"""Operator completion refuses in the same cases as the labeler's Complete button.

``labeling_work set-task-state --state complete`` and ``POST
/api/admin/tasks/<id>/state`` used to complete any task unconditionally. They now
run the browser's completion checks (unapplied saves, subject-mask component
review status, detection frame decisions) and record that an operator completed
the task on the labeler's behalf. Reopening and same-state calls are unchanged.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fisheye.labeling import web
from fisheye.labeling.task_completion import (
    OPERATOR_COMPLETION_CONTRACT,
    check_task_completion_ready,
)
from fisheye.utils import labeling_work
from tests.unit.fisheye.test_labeling_web_routes import _json_request, _running_server
from tests.unit.fisheye.test_mask_tail_apply_refresh import browser_context, reviewed_archive  # noqa: F401
from tests.unit.fisheye.test_web_mask_tail_apply_integration import request

TASK = "original-mask"


@pytest.fixture
def mask_task(reviewed_archive, tmp_path):  # noqa: F811
    path, root, initial = reviewed_archive
    store, _runtime = browser_context(reviewed_archive, tmp_path)
    store.upsert_labeling_user(user_id="reviewer", status="active")
    run = root[initial["paths"]["mask_edit"]]
    edited = np.asarray(run["masks_roi"][1, 0]).copy()
    edited[4:9, 100:107] = 1
    try:
        yield store, tmp_path / "review.sqlite", edited
    finally:
        store.close()


def _save(store, mask, *, apply_id=None):
    session = store.create_session(task_id=TASK, user="reviewer")
    route = f"/api/sessions/{session.session_id}/subject-mask"
    with _running_server(store, user="reviewer") as base:
        status, nav = request(base, route + "/nav", {"roi_idx": 1})
        assert status == 200, nav
        status, saved = request(base, route + "/save", {
            "mask": web._raw_array_payload(mask), "target_token": nav["state"]["target_token"], "advance": False,
        })
        assert status == 200, saved
        if apply_id is not None:
            status, state = request(base, route + "/state")
            assert status == 200, state
            status, applied = request(base, route + "/apply", {
                "apply_id": apply_id, "target_token": state["state"]["target_token"],
            })
            assert status == 200, applied
    store.close_session(session_id=session.session_id, user="reviewer")


def _set_review(store, review_state):
    session = store.create_session(task_id=TASK, user="reviewer")
    route = f"/api/sessions/{session.session_id}/subject-mask"
    with _running_server(store, user="reviewer") as base:
        status, state = request(base, route + "/state")
        assert status == 200, state
        status, reviewed = request(base, route + "/review-status", {
            "state": review_state, "target_token": state["state"]["target_token"],
        })
        assert status == 200, reviewed
    store.close_session(session_id=session.session_id, user="reviewer")


def _cli_complete(store_path, capsys, *, reason=None):
    argv = ["--store", str(store_path), "set-task-state", "--task-id", TASK,
            "--state", "complete", "--user", "operator"]
    if reason:
        argv += ["--reason", reason]
    rc = labeling_work.main(argv)
    return rc, json.loads(capsys.readouterr().out)


def test_cli_refuses_a_mask_task_whose_component_review_is_unset(mask_task, capsys):
    store, store_path, _edited = mask_task

    rc, payload = _cli_complete(store_path, capsys)

    assert rc == 2
    assert payload["ok"] is False
    assert payload["error"] == "component_review_pending"
    assert payload["completion_check"]["required_action"] == "set_component_review_status_before_completing_task"
    assert store.get_task(TASK)["state"] != "complete"
    assert store.list_events(task_id=TASK, event_type="task_completed") == []


def test_cli_refuses_a_task_with_an_unapplied_save(mask_task, capsys):
    store, store_path, edited = mask_task
    _save(store, edited)

    rc, payload = _cli_complete(store_path, capsys)

    assert rc == 2
    assert payload["error"] == "unapplied_session_edits"
    assert payload["completion_check"]["unapplied_session_edit_count"] == 1
    assert store.get_task(TASK)["state"] != "complete"


def test_cli_completes_a_ready_mask_task_and_records_the_operator(mask_task, capsys):
    store, store_path, edited = mask_task
    _save(store, edited, apply_id="apply-1")
    _set_review(store, "approved")

    rc, payload = _cli_complete(store_path, capsys, reason="labeler finished; operator completes")

    assert rc == 0, payload
    assert payload["ok"] is True
    assert payload["task"]["state"] == "complete"
    assert payload["completion_check"]["ready"] is True
    events = store.list_events(task_id=TASK, event_type="task_completed")
    assert len(events) == 1
    after = events[0]["after"]
    assert events[0]["user"] == "operator"
    assert after["operator_completion_contract"] == OPERATOR_COMPLETION_CONTRACT
    assert after["completed_by_operator"] == "operator"
    assert after["completed_on_behalf_of"] == "reviewer"
    assert after["completion_path"] == "labeling_work set-task-state"
    assert after["operator_completion_reason"] == "labeler finished; operator completes"


def test_check_reports_ready_only_after_review_status_is_set(mask_task):
    store, _store_path, _edited = mask_task

    before = check_task_completion_ready(store, store.get_task(TASK))
    _set_review(store, "needs_review")
    after = check_task_completion_ready(store, store.get_task(TASK))

    assert before.ready is False and before.error == "component_review_pending"
    assert after.ready is True
    assert after.guard["component_review_state"] == "needs_review"


def test_admin_route_refuses_then_completes_a_mask_task(mask_task):
    store, _store_path, _edited = mask_task
    store.upsert_labeling_user(user_id="admin", status="active")

    with _running_server(store, user="admin", admin_users=("admin",)) as base_url:
        refused_status, refused = _json_request(
            base_url, f"/api/admin/tasks/{TASK}/state", method="POST", payload={"state": "complete"},
        )
    assert refused_status == 409, refused
    assert refused["error"] == "component_review_pending"
    assert store.get_task(TASK)["state"] != "complete"

    _set_review(store, "approved")
    with _running_server(store, user="admin", admin_users=("admin",)) as base_url:
        done_status, done = _json_request(
            base_url, f"/api/admin/tasks/{TASK}/state", method="POST",
            payload={"state": "complete", "reason": "approved by admin"},
        )
    assert done_status == 200, done
    assert done["task"]["state"] == "complete"
    after = store.list_events(task_id=TASK, event_type="task_completed")[0]["after"]
    assert after["completed_by_operator"] == "admin"
    assert after["completed_on_behalf_of"] == "reviewer"
    assert after["completion_path"] == "/api/admin/tasks/{task_id}/state"
    assert after["operator_completion_reason"] == "approved by admin"


def test_reopening_runs_no_completion_check(mask_task, capsys):
    store, store_path, edited = mask_task
    _save(store, edited, apply_id="apply-1")
    _set_review(store, "approved")
    assert _cli_complete(store_path, capsys)[0] == 0

    rc = labeling_work.main(["--store", str(store_path), "set-task-state", "--task-id", TASK,
                             "--state", "pending", "--user", "operator"])
    payload = json.loads(capsys.readouterr().out)
    again_rc, again = _cli_complete(store_path, capsys)

    assert rc == 0
    assert payload["task"]["state"] == "pending"
    assert "completion_check" not in payload
    assert len(store.list_events(task_id=TASK, event_type="task_reopened")) == 1
    # Completing again re-runs the check; the approved review still holds.
    assert again_rc == 0, again
    assert again["completion_check"]["ready"] is True
