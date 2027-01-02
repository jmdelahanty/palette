"""An Apply that changes approved mask pixels sets the component's review back to needs_review.

Through the editor's own save, Apply and review-status routes.
"""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from fisheye.labeling import web
from fisheye.labeling.web_subject_mask_deferred_review import REOPENED_METHOD, REVIEW_STATUS_EVENT
from fisheye.tune import refined_subject_mask_review as review_mod
from tests.unit.fisheye.test_labeling_web_routes import _running_server
from tests.unit.fisheye.test_mask_tail_apply_refresh import browser_context, reviewed_archive  # noqa: F401
from tests.unit.fisheye import test_web_mask_absent_mark as absent
from tests.unit.fisheye.test_web_mask_absent_mark import (  # noqa: F401  (fixtures)
    _node_scratch_outside_tmp,  # autouse: without it the seeded tests skip
    no_registry,
    seeded,
    seeded_store,
)
from tests.unit.fisheye.test_web_mask_tail_apply_integration import request

USER = "reviewer"
COMPONENT = "subject_body"


class Editor:
    def __init__(self, base, store, task_id):
        self.base, self.store, self.task_id = base, store, task_id
        self.session = store.create_session(task_id=task_id, user=USER)
        self.route = f"/api/sessions/{self.session.session_id}/subject-mask"

    def state(self):
        status, out = request(self.base, self.route + "/state")
        assert status == 200, out
        return out["state"]

    def save(self, roi, mask):
        status, nav = request(self.base, self.route + "/nav", {"roi_idx": roi})
        assert status == 200, nav
        status, out = request(self.base, self.route + "/save", {
            "mask": web._raw_array_payload(mask), "target_token": nav["state"]["target_token"], "advance": False})
        assert status == 200, out

    def apply(self, apply_id):
        return request(self.base, self.route + "/apply", {"apply_id": apply_id, "target_token": self.state()["target_token"]})

    def review(self, state):
        return request(self.base, self.route + "/review-status", {"state": state, "target_token": self.state()["target_token"]})


@pytest.fixture
def served(reviewed_archive, tmp_path):
    path, root, initial = reviewed_archive
    store, _runtime = browser_context(reviewed_archive, tmp_path)
    store.upsert_labeling_user(user_id=USER, status="active")
    run_path = initial["paths"]["mask_edit"]
    try:
        with _running_server(store, user=USER) as base:
            yield path, store, base, run_path
    finally:
        store.close()


def _run(path, run_path):
    return zarr.open_group(str(path), mode="r", use_consolidated=False)[run_path]


def _review(path, run_path):
    attrs = _run(path, run_path).attrs
    return dict((attrs.get("component_review_statuses") or {}).get(COMPONENT) or {}), dict(
        attrs.get("refined_subject_mask_review_status") or {})


def _edited(path, run_path, roi, rows, cols):
    mask = np.asarray(_run(path, run_path)["masks_roi"][roi, 0]).copy()
    mask[rows, cols] = 1 - mask[rows, cols]
    return mask


def test_an_edit_applied_after_approval_reopens_the_review_and_says_so(served):
    path, store, base, run_path = served
    editor = Editor(base, store, "original-mask")
    editor.save(0, _edited(path, run_path, 0, slice(2, 6), slice(2, 8)))
    status, first = editor.apply("a1")
    assert status == 200 and first["result"]["review_reopened"] is None, first  # nothing was approved yet
    status, approved = editor.review("approved")
    assert status == 200, approved
    component, _run_review = _review(path, run_path)
    assert component["state"] == "approved" and component["reviewer"] == USER

    edit = _edited(path, run_path, 1, slice(20, 30), slice(20, 40))
    editor.save(1, edit)
    status, out = editor.apply("a2")
    assert status == 200, out
    reopened = out["result"]["review_reopened"]
    assert reopened == {
        "component_name": COMPONENT, "state": "needs_review", "run_state_before": "approved",
        "task_state_before": None, "approved_by": USER, "approved_at_utc": component["timestamp_utc"],
        "changed_row_count": 1, "changed_rows": [1],
    }
    approved_component = dict(component)
    component, run_review = _review(path, run_path)
    assert component["state"] == "needs_review" and component["method"] == REOPENED_METHOD
    assert REOPENED_METHOD == "reopened_by_mask_edit"
    # What the part was approved for is carried over.
    assert approved_component["intended_use"] and component["intended_use"] == approved_component["intended_use"]
    assert "apply a2" in component["notes"] and "1 row(s) changed" in component["notes"]
    assert run_review["state"] != "approved"
    np.testing.assert_array_equal(np.asarray(_run(path, run_path)["masks_roi"][1, 0]), (edit > 0).astype(np.uint8))
    # The editor's state and the audit trail carry it.
    assert out["state"]["component_review_status"]["state"] == "needs_review"
    event = store.get_event_for_target(
        task_id="original-mask", event_type=REVIEW_STATUS_EVENT,
        target={"component_name": COMPONENT, "refined_run": run_path.split("/")[1]},
    )
    assert event["after"]["component_review_status"]["method"] == REOPENED_METHOD
    assert event["before"]["component_review_statuses"][COMPONENT]["state"] == "approved"

    # Approving again covers the edited pixels; a later Apply of the same pixels leaves it approved.
    assert editor.review("approved")[0] == 200
    editor.save(1, edit)
    status, same = editor.apply("a3")
    assert status == 200 and same["result"]["review_reopened"] is None, same
    assert _review(path, run_path)[0]["state"] == "approved"


def test_an_unchanged_row_of_a_run_never_made_from_a_seed_keeps_the_approval(served):
    """Older runs hold rows whose mask differs from the source run's with the applied-edit flag off.
    Every row of such a run counts as labelled whatever the flag says, so re-saving one unchanged
    turns the flag on (the writer's rule) and leaves the approval alone."""
    from fisheye.shared import subject_mask_seed_validity as seed_validity

    path, store, base, run_path = served
    assert seed_validity.refined_run_row_validity_terms(_run(path, run_path)) is None
    writable = zarr.open_group(str(path), mode="r+", use_consolidated=False)[run_path]
    column = list(writable.attrs["mask_labels"]).index(COMPONENT)
    stored = _edited(path, run_path, 1, slice(4, 9), slice(4, 9))
    writable["masks_roi"][1, column] = stored  # written by a tool that sets no flag
    assert not bool(np.asarray(writable["edit_applied"][1, column]))

    editor = Editor(base, store, "original-mask")
    assert editor.review("approved")[0] == 200
    approved = _review(path, run_path)[0]
    editor.save(1, stored)
    status, out = editor.apply("unchanged")
    assert status == 200 and out["result"]["review_reopened"] is None, out
    assert _review(path, run_path)[0] == approved
    assert bool(np.asarray(_run(path, run_path)["edit_applied"][1, column]))
    np.testing.assert_array_equal(np.asarray(_run(path, run_path)["masks_roi"][1, column]), stored)


def test_a_state_other_than_approved_is_left_alone(served):
    path, store, base, run_path = served
    editor = Editor(base, store, "original-mask")
    editor.save(0, _edited(path, run_path, 0, slice(2, 6), slice(2, 8)))
    assert editor.apply("a1")[0] == 200
    before = _review(path, run_path)[0]
    assert editor.review("rejected")[0] == 200
    rejected = _review(path, run_path)[0]
    editor.save(0, _edited(path, run_path, 0, slice(10, 12), slice(10, 12)))
    status, out = editor.apply("a2")
    assert status == 200 and out["result"]["review_reopened"] is None
    assert before.get("state", "pending") != "approved" and _review(path, run_path)[0] == rejected


def test_the_review_is_reopened_before_the_pixels_so_a_failed_write_cannot_leave_approved_edits(served, monkeypatch):
    path, store, base, run_path = served
    editor = Editor(base, store, "original-mask")
    editor.save(0, _edited(path, run_path, 0, slice(2, 6), slice(2, 8)))
    assert editor.apply("a1")[0] == 200 and editor.review("approved")[0] == 200
    pixels_before = np.asarray(_run(path, run_path)["masks_roi"][:]).copy()
    edit = _edited(path, run_path, 1, slice(20, 30), slice(20, 40))
    editor.save(1, edit)

    real_writer = review_mod._apply_refined_subject_roi_rows

    def failing_writer(**_kwargs):
        raise RuntimeError("disk went away")

    monkeypatch.setattr(review_mod, "_apply_refined_subject_roi_rows", failing_writer)
    status, out = editor.apply("a2")
    assert status != 200, out
    # Nothing was written, and the stored state no longer claims approval.
    np.testing.assert_array_equal(np.asarray(_run(path, run_path)["masks_roi"][:]), pixels_before)
    assert _review(path, run_path)[0]["state"] == "needs_review"

    monkeypatch.setattr(review_mod, "_apply_refined_subject_roi_rows", real_writer)
    status, out = editor.apply("a2")
    assert status == 200, out
    np.testing.assert_array_equal(np.asarray(_run(path, run_path)["masks_roi"][1, 0]), (edit > 0).astype(np.uint8))
    assert _review(path, run_path)[0]["state"] == "needs_review"


def test_a_task_on_some_rows_loses_its_own_approval_and_can_give_it_again(served):
    path, store, base, run_path = served
    run_name = run_path.split("/")[1]
    for task_id, rows in (("part-0", [0]), ("part-1", [1])):
        store.upsert_task(
            recording_id="rec", task_id=task_id, workflow_kind="subject_mask_component", run_name=run_name,
            component_name=COMPONENT, scope={"zarr_path": str(path), "refined_run": run_name, "target_roi_indices": rows},
        )
    first, second = Editor(base, store, "part-0"), Editor(base, store, "part-1")
    first.save(0, _edited(path, run_path, 0, slice(2, 6), slice(2, 8)))
    assert first.apply("p0-a1")[0] == 200
    assert first.review("approved")[0] == 200
    assert _review(path, run_path)[0].get("state", "pending") != "approved"  # row 1's task has not approved
    assert second.review("approved")[0] == 200
    assert _review(path, run_path)[0]["state"] == "approved"

    # The first task edits its row again: its own approval and the run's are withdrawn; the other task's stands.
    first.save(0, _edited(path, run_path, 0, slice(40, 44), slice(40, 44)))
    status, out = first.apply("p0-a2")
    assert status == 200, out
    reopened = out["result"]["review_reopened"]
    assert reopened["run_state_before"] == "approved" and reopened["task_state_before"] == "approved"
    assert reopened["changed_rows"] == [0]
    assert _review(path, run_path)[0]["state"] == "needs_review"
    assert first.state()["task_review_scope"]["state"] == "needs_review"
    assert second.state()["task_review_scope"]["state"] == "approved"

    # Approving the edited row's task again brings the run back, with no second look at row 1 required.
    assert first.review("approved")[0] == 200
    assert _review(path, run_path)[0]["state"] == "approved"


def test_a_task_on_some_rows_loses_its_own_approval_when_the_run_was_never_approved(served):
    path, store, base, run_path = served
    run_name = run_path.split("/")[1]
    for task_id, rows in (("part-0", [0]), ("part-1", [1])):
        store.upsert_task(
            recording_id="rec", task_id=task_id, workflow_kind="subject_mask_component", run_name=run_name,
            component_name=COMPONENT, scope={"zarr_path": str(path), "refined_run": run_name, "target_roi_indices": rows},
        )
    first = Editor(base, store, "part-0")
    assert first.review("approved")[0] == 200  # row 1's task has not: the run is not approved
    assert _review(path, run_path)[0].get("state", "pending") != "approved"
    first.save(0, _edited(path, run_path, 0, slice(2, 6), slice(2, 8)))
    status, out = first.apply("p0-a1")
    assert status == 200, out
    reopened = out["result"]["review_reopened"]
    assert reopened["task_state_before"] == "approved" and reopened["run_state_before"] != "approved"
    assert reopened["approved_by"] is None and reopened["changed_rows"] == [0]
    assert first.state()["task_review_scope"]["state"] == "needs_review"


# --- a mark, or an applied-edit flag, changed by an Apply that changes no pixel ----


def _approve_eye_left(store, tasks, base):
    """Both tasks that cover eye_left approve, so the part is approved on the run."""

    editors = {kind: absent.Editor(base, store, tasks[kind]) for kind in ("missing", "seeded")}
    for editor in editors.values():
        status, out = request(base, editor.route + "/review-status", {
            "state": "approved", "target_token": editor.current()["state"]["target_token"]})
        assert status == 200, out
    return editors


def _eye_left_review(path):
    return dict((absent._run(path).attrs.get("component_review_statuses") or {}).get("eye_left") or {})


def test_an_absent_mark_applied_on_an_empty_row_after_approval_reopens_the_review(seeded):
    """No pixel changes, and the row becomes valid for training: that is a change of what was approved."""
    path, store, tasks, base, shape = seeded
    editors = _approve_eye_left(store, tasks, base)
    assert _eye_left_review(path)["state"] == "approved"
    row = absent.EMPTY_ROW
    assert not absent._cell(path, "seed_valid", "eye_left", row)

    missing = editors["missing"]
    assert missing.save(row, np.zeros(shape, np.uint8), marked_absent=True)[0] == 200
    status, out = missing.apply("mark-after-approval")
    assert status == 200, out
    reopened = out["result"]["review_reopened"]
    assert reopened["changed_rows"] == [row] and reopened["run_state_before"] == "approved"
    assert absent._cell(path, "marked_absent", "eye_left", row) is True
    assert _eye_left_review(path)["state"] == "needs_review"

    # Approved again with the mark in place; applying the same marked, empty row again changes nothing.
    status, out = request(base, missing.route + "/review-status", {
        "state": "approved", "target_token": missing.current()["state"]["target_token"]})
    assert status == 200, out
    assert _eye_left_review(path)["state"] == "approved"
    assert missing.save(row, np.zeros(shape, np.uint8), marked_absent=True)[0] == 200
    status, out = missing.apply("same-mark")
    assert status == 200 and out["result"]["review_reopened"] is None, out
    assert _eye_left_review(path)["state"] == "approved"


def test_identical_pixels_that_turn_the_applied_edit_flag_on_reopen_the_review(seeded):
    """A row written by a tool that sets no flag: the stored mask differs from the seed and the
    flag says it does not. Applying the same pixels makes the writer set the flag, and the row
    becomes valid for training without a pixel changing."""
    path, store, tasks, base, shape = seeded
    row = absent.EMPTY_ROW
    run = zarr.open_group(str(path), mode="r+", use_consolidated=False)[
        f"refined_subject_masks_runs/{absent.EDITABLE}"]
    column = list(run.attrs["mask_labels"]).index("eye_left")
    drawn = absent._drawn(shape)
    run["masks_roi"][row, column] = drawn
    assert not absent._cell(path, "edit_applied", "eye_left", row)

    editors = _approve_eye_left(store, tasks, base)
    assert _eye_left_review(path)["state"] == "approved"
    missing = editors["missing"]
    assert missing.save(row, drawn)[0] == 200
    status, out = missing.apply("same-pixels")
    assert status == 200, out
    assert out["result"]["review_reopened"]["changed_rows"] == [row]
    assert absent._cell(path, "edit_applied", "eye_left", row) is True
    assert _eye_left_review(path)["state"] == "needs_review"

    # The same pixels once more: the flag already says what the writer writes, so nothing changes.
    status, out = request(base, missing.route + "/review-status", {
        "state": "approved", "target_token": missing.current()["state"]["target_token"]})
    assert status == 200, out
    assert missing.save(row, drawn)[0] == 200
    status, out = missing.apply("same-pixels-again")
    assert status == 200 and out["result"]["review_reopened"] is None, out
    assert _eye_left_review(path)["state"] == "approved"


def test_identical_pixels_on_a_row_the_seed_already_made_valid_keep_the_approval(seeded):
    """The same flag flip on a row whose seed was valid: it counted as labelled before and it
    counts after, so nothing an approval covered has changed."""
    path, store, tasks, base, shape = seeded
    run = zarr.open_group(str(path), mode="r+", use_consolidated=False)[
        f"refined_subject_masks_runs/{absent.EDITABLE}"]
    column = list(run.attrs["mask_labels"]).index("eye_left")
    row = next(r for r in range(int(run["masks_roi"].shape[0])) if bool(run["seed_valid"][r, column]))
    assert row != absent.EMPTY_ROW
    stored = np.asarray(run["masks_roi"][row, column]).copy()
    stored[0:2, 0:2] = 1 - stored[0:2, 0:2]
    run["masks_roi"][row, column] = stored  # written by a tool that sets no flag
    assert not absent._cell(path, "edit_applied", "eye_left", row)

    editors = _approve_eye_left(store, tasks, base)
    approved = _eye_left_review(path)
    assert approved["state"] == "approved"
    seeded_task = editors["seeded"]
    assert seeded_task.save(row, stored)[0] == 200
    status, out = seeded_task.apply("same-pixels-valid-seed")
    assert status == 200 and out["result"]["review_reopened"] is None, out
    assert absent._cell(path, "edit_applied", "eye_left", row) is True
    assert _eye_left_review(path) == approved
