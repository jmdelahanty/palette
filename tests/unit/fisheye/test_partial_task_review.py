"""A task covering only some rows of a run cannot approve the whole run.

cam96 (2026-08-06) was split into three row-disjoint mask tasks; the first
labeler's approval stamped every row of the run approved, including the 99
rows nobody had opened.  These tests hold the run's approval until every row
is approved in its task.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fisheye.labeling import web as labeling_web
from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.partial_task_review import (
    SCOPED_REVIEW_EVENT,
    RunReviewTarget,
    record_scoped_review,
    task_scope_rows,
)
from tests.unit.fisheye.test_labeling_web_routes import (
    _add_active_labeling_users,
    _install_mutable_keypoint_route_backend,
    _json_request,
    _mutable_keypoint_route_session,
    _running_server,
)

REFINED = "refined_subject_masks_001"


# --------------------------------------------------------------------------
# Row scope


def test_scope_without_rows_covers_the_whole_run():
    assert task_scope_rows({}, total_rows=4) is None
    assert task_scope_rows({"include_all": True}, total_rows=4) is None
    assert task_scope_rows({"target_roi_indices": []}, total_rows=4) is None


def test_scope_naming_every_row_covers_the_whole_run():
    assert task_scope_rows({"target_roi_indices": [3, 2, 1, 0]}, total_rows=4) is None


def test_scope_rows_keep_only_rows_inside_the_run():
    assert task_scope_rows({"target_roi_indices": [1, 9, -1]}, total_rows=4) == frozenset({1})


def test_target_frames_count_only_where_the_editor_honours_them():
    scope = {"target_frames": [43]}
    # Keypoint runs map frames to rows; mask runs select by roi index only.
    assert task_scope_rows(scope, total_rows=2, frame_indices=[42, 43]) == frozenset({1})
    assert task_scope_rows(scope, total_rows=2) is None
    both = {"target_frames": [42], "target_roi_indices": [1]}
    assert task_scope_rows(both, total_rows=2, frame_indices=[42, 43]) is None


# --------------------------------------------------------------------------
# Coverage in the store


def _mask_target(zarr_path: str) -> RunReviewTarget:
    return RunReviewTarget(
        workflow_kind="subject_mask_component",
        zarr_path=zarr_path,
        run_name=REFINED,
        component_name="subject_body",
    )


def _mask_scope(zarr_path: str, rows) -> dict[str, object]:
    return {
        "zarr_path": zarr_path,
        "refined_run": REFINED,
        "component_name": "subject_body",
        "target_roi_indices": list(rows),
    }


def _add_mask_task(store, task_id, user, scope, *, component="subject_body", state="pending"):
    store.upsert_task(
        task_id=task_id,
        recording_id="rec-a",
        workflow_kind="subject_mask_component",
        run_name=REFINED,
        component_name=component,
        scope=scope,
        state=state,
        task_assignee_user=user,
    )


@pytest.fixture
def store(tmp_path):
    store = LabelingStore(tmp_path / "labeling_work.sqlite")
    store.initialize()
    _add_active_labeling_users(store, "alice", "bob")
    try:
        yield store
    finally:
        store.close()


def test_run_takes_approval_only_when_every_row_is_approved(store):
    zarr = "/data/rec_training.zarr"
    target = _mask_target(zarr)
    _add_mask_task(store, "part1", "alice", _mask_scope(zarr, [0, 1]))
    _add_mask_task(store, "part2", "bob", _mask_scope(zarr, [2, 3]))

    first = record_scoped_review(
        store, task_id="part1", recording_id="rec-a", user="alice",
        scope=_mask_scope(zarr, [0, 1]), target=target, total_rows=4, state="approved",
    )
    assert first.write_run_status is False
    assert first.rows_awaiting_approval == 2

    second = record_scoped_review(
        store, task_id="part2", recording_id="rec-a", user="bob",
        scope=_mask_scope(zarr, [2, 3]), target=target, total_rows=4, state="approved",
    )
    assert second.write_run_status is True
    assert second.rows_awaiting_approval == 0
    assert second.approving_task_ids == ("part1", "part2")


def test_a_later_non_approval_withdraws_the_tasks_rows(store):
    zarr = "/data/rec_training.zarr"
    target = _mask_target(zarr)
    _add_mask_task(store, "part1", "alice", _mask_scope(zarr, [0, 1]))
    _add_mask_task(store, "part2", "bob", _mask_scope(zarr, [2, 3]))
    record_scoped_review(
        store, task_id="part1", recording_id="rec-a", user="alice",
        scope=_mask_scope(zarr, [0, 1]), target=target, total_rows=4, state="approved",
    )
    withdrawn = record_scoped_review(
        store, task_id="part1", recording_id="rec-a", user="alice",
        scope=_mask_scope(zarr, [0, 1]), target=target, total_rows=4, state="needs_review",
    )
    # A non-approval still reaches the run: it claims nothing was reviewed.
    assert withdrawn.write_run_status is True
    last = record_scoped_review(
        store, task_id="part2", recording_id="rec-a", user="bob",
        scope=_mask_scope(zarr, [2, 3]), target=target, total_rows=4, state="approved",
    )
    assert last.write_run_status is False
    assert last.rows_awaiting_approval == 2


def test_other_components_runs_stores_and_superseded_tasks_do_not_count(store):
    zarr = "/data/rec_training.zarr"
    target = _mask_target(zarr)
    rest = _mask_scope(zarr, [2, 3])
    _add_mask_task(store, "part1", "alice", _mask_scope(zarr, [0, 1]))
    _add_mask_task(store, "bladder", "alice", {**rest, "component_name": "swim_bladder"}, component="swim_bladder")
    _add_mask_task(store, "other-store", "alice", {**rest, "zarr_path": "/data/other.zarr"})
    _add_mask_task(store, "other-run", "alice", {**rest, "refined_run": "refined_other"})
    _add_mask_task(store, "old", "alice", rest, state="superseded")
    for task_id in ("bladder", "other-store", "other-run", "old"):
        store.record_event(
            task_id=task_id, recording_id="rec-a", user="alice", event_type=SCOPED_REVIEW_EVENT,
            target=target.event_target(), after={"state": "approved"},
        )
    outcome = record_scoped_review(
        store, task_id="part1", recording_id="rec-a", user="alice",
        scope=_mask_scope(zarr, [0, 1]), target=target, total_rows=4, state="approved",
    )
    assert outcome.write_run_status is False
    assert outcome.rows_awaiting_approval == 2


def test_whole_run_task_records_nothing(store):
    zarr = "/data/rec_training.zarr"
    _add_mask_task(store, "all", "alice", {"zarr_path": zarr, "refined_run": REFINED})
    outcome = record_scoped_review(
        store, task_id="all", recording_id="rec-a", user="alice",
        scope={"zarr_path": zarr, "refined_run": REFINED}, target=_mask_target(zarr),
        total_rows=4, state="approved",
    )
    assert outcome is None
    assert store.list_events(task_id="all", event_type=SCOPED_REVIEW_EVENT) == []


# --------------------------------------------------------------------------
# Subject-mask route, real refined run


def _mask_runtime_configure(zarr_path, source, leases):
    from fisheye.tune import refined_subject_mask_review as review_mod

    def configure(state):
        for lease, task_id, user, rows in leases:
            fresh_root = review_mod.open_zarr_root(zarr_path, mode="a")
            fresh_refined = review_mod._open_existing_refined_subject_run(fresh_root, REFINED)
            state.subject_mask_sessions[lease.session_id] = labeling_web.SubjectMaskRuntimeSession(
                session_id=lease.session_id, task_id=task_id, recording_id="rec-a",
                user=user, zarr_path=str(zarr_path), root=fresh_root,
                source=source, refined=fresh_refined, roi_images=SimpleNamespace(),
                component_name="subject_body", comp_idx=0,
                roi_indices=np.asarray(rows, dtype=np.int32),
            )

    return configure


def _component_review(zarr_path):
    from fisheye.tune import refined_subject_mask_review as review_mod

    root = review_mod.open_zarr_root(zarr_path, mode="r", use_consolidated=False)
    reviews = root[f"refined_subject_masks_runs/{REFINED}"].attrs.get("component_review_statuses") or {}
    return reviews.get("subject_body")


def _review(base_url, lease, state):
    nav_status, nav = _json_request(
        base_url, f"/api/sessions/{lease.session_id}/subject-mask/nav", method="POST", payload={"position": 0},
    )
    assert nav_status == 200, nav
    return _json_request(
        base_url, f"/api/sessions/{lease.session_id}/subject-mask/review-status",
        method="POST", payload={"state": state, "target_token": nav["state"]["target_token"]},
    )


def test_mask_route_holds_approval_until_the_last_rows_task_approves(tmp_path, store):
    from fisheye.tune import refined_subject_mask_review as review_mod
    from tests.unit.fisheye.test_refined_subject_mask_review import _build_subject_review_root

    zarr_path = tmp_path / "subject_split.zarr"
    root = _build_subject_review_root(zarr_path=zarr_path)
    source, refined = review_mod.prepare_refined_subject_run(
        root, subject_run="subject_masks_001", refined_run=REFINED, components=("subject_body",),
    )
    assert int(refined.group["masks_roi"].shape[0]) == 2
    _add_mask_task(store, "part1", "alice", _mask_scope(str(zarr_path), [0]))
    _add_mask_task(store, "part2", "bob", _mask_scope(str(zarr_path), [1]))
    lease_a = store.create_session(task_id="part1", user="alice", ttl_seconds=600)
    configure = _mask_runtime_configure(zarr_path, source, [(lease_a, "part1", "alice", [0])])

    with _running_server(store, user="alice", configure_state=configure) as base_url:
        status, held = _review(base_url, lease_a, "approved")
        assert status == 200, held
        assert held["state"]["task_review_scope"] == {
            "state": "approved", "rows_in_task": 1, "rows_in_run": 2, "rows_awaiting_approval": 1,
        }
        assert held["result"]["component_review_status"]["state"] == "pending"
        assert held["mutation"]["audit_event_type"] == SCOPED_REVIEW_EVENT
        assert (_component_review(zarr_path) or {}).get("state", "pending") == "pending"
        # The labeler's own recorded state lets the task complete.
        done_status, done = _json_request(
            base_url, "/api/tasks/part1/complete", method="POST",
            payload={"session_id": lease_a.session_id, "expected_user": "alice"},
        )
        assert done_status == 200, done

    lease_b = store.create_session(task_id="part2", user="bob", ttl_seconds=600)
    configure = _mask_runtime_configure(zarr_path, source, [(lease_b, "part2", "bob", [1])])
    with _running_server(store, user="bob", configure_state=configure) as base_url:
        status, written = _review(base_url, lease_b, "approved")
        assert status == 200, written
        assert written["result"]["component_review_status"]["state"] == "approved"
    review = _component_review(zarr_path)
    assert review["state"] == "approved"
    assert review["reviewer"] == "bob"
    assert "part1, part2" in review["notes"]


def test_mask_task_cannot_complete_on_another_tasks_run_approval(tmp_path, store):
    """The cam96 shape: the run already says approved, this task's rows were never reviewed."""
    from fisheye.tune import refined_subject_mask_review as review_mod
    from tests.unit.fisheye.test_refined_subject_mask_review import _build_subject_review_root

    zarr_path = tmp_path / "subject_stamped.zarr"
    root = _build_subject_review_root(zarr_path=zarr_path)
    source, refined = review_mod.prepare_refined_subject_run(
        root, subject_run="subject_masks_001", refined_run=REFINED, components=("subject_body",),
    )
    review_mod.apply_component_review_status(
        refined.parent, REFINED, refined.group, component_name="subject_body",
        state="approved", method="manual", intended_use="training", reviewer="alice",
        notes=None, zarr_path=str(zarr_path),
    )
    _add_mask_task(store, "part2", "alice", _mask_scope(str(zarr_path), [1]))
    lease = store.create_session(task_id="part2", user="alice", ttl_seconds=600)
    configure = _mask_runtime_configure(zarr_path, source, [(lease, "part2", "alice", [1])])

    with _running_server(store, user="alice", configure_state=configure) as base_url:
        status, done = _json_request(
            base_url, "/api/tasks/part2/complete", method="POST",
            payload={"session_id": lease.session_id, "expected_user": "alice"},
        )
        assert status == 409, done
        assert done["error"] == "component_review_pending"


# --------------------------------------------------------------------------
# Keypoint route


def test_keypoint_route_holds_approval_for_a_frame_scoped_task(tmp_path, monkeypatch, store):
    _install_mutable_keypoint_route_backend(monkeypatch)
    import sys

    backend = sys.modules["fisheye.tune.keypoint_review_backend"]
    calls: list[dict[str, object]] = []

    def apply_review_status(session, **kwargs):
        calls.append(dict(kwargs))
        return {"review_status": {"state": kwargs["state"], "notes": kwargs.get("notes")}}

    monkeypatch.setattr(backend, "apply_review_status", apply_review_status)
    review_session = _mutable_keypoint_route_session(tmp_path)
    zarr = str(review_session.zarr_path)
    for task_id, scope in (
        ("kp-1", {"zarr_path": zarr, "refined_run": "refined-a", "target_frames": [42]}),
        ("kp-2", {"zarr_path": zarr, "refined_run": "refined-a", "target_roi_indices": [1]}),
    ):
        store.upsert_task(
            task_id=task_id, recording_id="rec-a", workflow_kind="keypoints",
            run_name="refined-a", scope=scope, task_assignee_user="alice",
        )
    leases = {t: store.create_session(task_id=t, user="alice", ttl_seconds=600) for t in ("kp-1", "kp-2")}

    def configure(state):
        for task_id, lease in leases.items():
            state.keypoint_sessions[lease.session_id] = labeling_web.KeypointRuntimeSession(
                session_id=lease.session_id, task_id=task_id, recording_id="rec-a", user="alice",
                review_session=review_session, task_roi_indices=np.asarray([0, 1], dtype=np.int64),
            )

    def review(base_url, lease, state):
        _, initial = _json_request(base_url, f"/api/sessions/{lease.session_id}/keypoints/state")
        return _json_request(
            base_url, f"/api/sessions/{lease.session_id}/keypoints/review-status",
            method="POST", payload={"state": state, "target_token": initial["state"]["target_token"]},
        )

    with _running_server(store, user="alice", configure_state=configure) as base_url:
        status, held = review(base_url, leases["kp-1"], "approved")
        assert status == 200, held
        assert held["result"]["task_review_scope"]["rows_awaiting_approval"] == 1
        assert calls == []
        status, bad = review(base_url, leases["kp-2"], "approve")
        assert status == 400, bad
        assert store.list_events(task_id="kp-2", event_type=SCOPED_REVIEW_EVENT) == []
        status, written = review(base_url, leases["kp-2"], "approved")
        assert status == 200, written
    assert len(calls) == 1
    assert calls[0]["state"] == "approved"
    assert "kp-1, kp-2" in str(calls[0]["notes"])
