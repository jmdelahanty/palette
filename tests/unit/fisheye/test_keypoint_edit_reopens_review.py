"""A keypoint edit applied to an approved version puts its review back to needs review."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.partial_task_review import apply_keypoint_review_status
from fisheye.labeling.web_keypoint_checkpoint_apply import apply_keypoint_checkpoints
from fisheye.labeling.web_keypoint_checkpoints import (
    KEYPOINT_APPLY_INFLIGHT_ATTR,
    KEYPOINT_APPLY_RECEIPTS_ATTR,
    keypoint_checkpoint_state,
    stage_keypoint_checkpoint,
)
from fisheye.labeling.web_keypoint_review_reopen import (
    REOPENED_METHOD,
    changed_checkpoint_rows,
    reopen_keypoint_review_after_edit,
)
from fisheye.labeling.web_runtimes import _get_keypoint_runtime
from fisheye.shared.keypoint_review_state import write_keypoint_review_status
from fisheye.training import native_mask_tail_review as native
from fisheye.tune import keypoint_review_backend as backend
from tests.unit.fisheye.native_mask_head_fixtures import build_native_store
from tests.unit.fisheye.test_keypoint_review_backend import _checkpoint_runtime, _valid_points

APPROVED = {
    "state": "approved", "method": "manual", "intended_use": "training",
    "timestamp_utc": "2026-12-22T05:57:30+00:00", "timestamp": "2026-12-22T05:57:30+00:00",
    "reviewer": "acceptor",
}


class _Backend:
    """The real backend, with the review write recorded and kept to the status attribute."""

    def __init__(self):
        self.review_writes = []

    def __getattr__(self, name):
        return getattr(backend, name)

    def apply_review_status(self, session, *, state, method, intended_use, reviewer, notes):
        self.review_writes.append(
            {"state": state, "method": method, "intended_use": intended_use, "reviewer": reviewer, "notes": notes}
        )
        payload = write_keypoint_review_status(
            session.refined.attrs,
            {"state": state, "method": method, "intended_use": intended_use, "reviewer": reviewer, "notes": notes},
        )
        return {"action": "apply_review_status", "changed": True, "review_status": payload}


def _stage(store, runtime, points):
    return stage_keypoint_checkpoint(
        store, runtime, user="alice", operation="replace_points", points=np.asarray(points).tolist()
    )


def _apply(store, runtime, module, apply_id):
    state = keypoint_checkpoint_state(store, runtime)
    return apply_keypoint_checkpoints(
        store, runtime, module, apply_id=apply_id,
        checkpoint_snapshot_sha256=str(state["checkpoint_snapshot_sha256"]),
    )


def _status(runtime):
    return runtime.review_session.refined.attrs.get("keypoint_review_status")


@pytest.fixture
def staged(tmp_path):
    store, runtime = _checkpoint_runtime(tmp_path, recovered=False)
    runtime.review_session.kp_roi_arr[0] = np.asarray(_valid_points(), dtype=np.float64)
    try:
        yield store, runtime, _Backend()
    finally:
        store.close()


def _moved():
    points = np.asarray(_valid_points(), dtype=np.float64)
    points[0] = [4.0, 4.0]
    return points


def test_an_apply_that_changes_a_row_reopens_an_approved_run(staged):
    store, runtime, module = staged
    runtime.review_session.refined.attrs["keypoint_review_status"] = dict(APPROVED)
    _stage(store, runtime, _moved())
    result = _apply(store, runtime, module, "apply-1")
    assert result["review_reopened"] == {
        "state": "needs_review", "method": REOPENED_METHOD,
        "refined_run": str(runtime.review_session.refined_run),
        "run_state_before": "approved", "task_state_before": None,
        "approved_by": "acceptor", "approved_at_utc": APPROVED["timestamp_utc"],
        "changed_row_count": 1, "changed_rows": [int(result["rows"][0])],
    }
    assert module.review_writes == [{
        "state": "needs_review", "method": REOPENED_METHOD, "intended_use": "training", "reviewer": "alice",
        "notes": "keypoint edit applied after approval (apply apply-1, 1 row(s) changed)",
    }]
    assert _status(runtime)["state"] == "needs_review"
    np.testing.assert_array_equal(np.asarray(runtime.review_session.kp_roi_arr[0]), _moved())
    # The receipt kept in the Zarr is unchanged in shape; a replay reports no second reopen.
    receipts = runtime.review_session.refined.attrs[KEYPOINT_APPLY_RECEIPTS_ATTR]
    assert "review_reopened" not in receipts["apply-1"]
    retry = _apply(store, runtime, module, "apply-1")
    assert retry["already_applied"] is True and len(module.review_writes) == 1


def test_a_further_apply_on_the_reopened_run_writes_no_second_review(staged):
    store, runtime, module = staged
    runtime.review_session.refined.attrs["keypoint_review_status"] = dict(APPROVED)
    _stage(store, runtime, _moved())
    _apply(store, runtime, module, "apply-1")
    # The route marks an Apply's effects complete before another may start.
    store.mark_session_checkpoint_apply_effects_complete(
        task_id="task-a", component_name="keypoints", apply_id="apply-1")
    again = _moved(); again[1] = [6.0, 6.0]
    _stage(store, runtime, again)
    result = _apply(store, runtime, module, "apply-2")
    assert result["review_reopened"] is None and len(module.review_writes) == 1


def test_an_apply_that_leaves_the_stored_row_as_it_is_changes_no_review_state(staged):
    """Saving a row exactly as it is stored is applied, and the approval stands."""
    store, runtime, module = staged
    # First Apply: the edited row is stored (points, and the row's reviewed state).
    _stage(store, runtime, _moved())
    _apply(store, runtime, module, "apply-1")
    store.mark_session_checkpoint_apply_effects_complete(
        task_id="task-a", component_name="keypoints", apply_id="apply-1")
    runtime.review_session.refined.attrs["keypoint_review_status"] = dict(APPROVED)
    # The same points again: nothing stored differs after this Apply.
    _stage(store, runtime, _moved())
    result = _apply(store, runtime, module, "apply-2")
    assert result["applied_checkpoint_count"] == 1 and result["canonical_zarr_mutated"] is False
    assert result["review_reopened"] is None and module.review_writes == []
    assert _status(runtime) == APPROVED


@pytest.mark.parametrize("status", [None, {**APPROVED, "state": "needs_review"}, {**APPROVED, "state": "pending"}])
def test_an_apply_on_a_run_that_is_not_approved_changes_no_review_state(staged, status):
    store, runtime, module = staged
    if status is not None:
        runtime.review_session.refined.attrs["keypoint_review_status"] = dict(status)
    _stage(store, runtime, _moved())
    result = _apply(store, runtime, module, "apply-1")
    assert result["applied_checkpoint_count"] == 1 and result["review_reopened"] is None
    assert module.review_writes == [] and _status(runtime) == status


def test_a_failed_review_write_is_a_clean_rejection_before_any_row_is_written(staged):
    store, runtime, module = staged
    runtime.review_session.refined.attrs["keypoint_review_status"] = dict(APPROVED)
    before = np.asarray(runtime.review_session.kp_roi_arr[0]).copy()
    _stage(store, runtime, _moved())

    def refuse(*_args, **_kwargs):
        raise RuntimeError("registry is read-only")

    module.apply_review_status = refuse
    with pytest.raises(RuntimeError, match="registry is read-only"):
        _apply(store, runtime, module, "apply-1")
    np.testing.assert_array_equal(np.asarray(runtime.review_session.kp_roi_arr[0]), before)
    assert KEYPOINT_APPLY_INFLIGHT_ATTR not in runtime.review_session.refined.attrs
    # The save is released, not lost: it can be applied again.
    assert keypoint_checkpoint_state(store, runtime)["unapplied_session_edit_count"] == 1


def test_the_review_is_reopened_before_the_rows_are_written(staged, monkeypatch):
    store, runtime, module = staged
    runtime.review_session.refined.attrs["keypoint_review_status"] = dict(APPROVED)
    _stage(store, runtime, _moved())
    from fisheye.labeling import web_keypoint_checkpoint_apply as apply_mod

    seen = []
    real = apply_mod._write_intended_rows

    def spy(session, intended, current):
        seen.append(session.refined.attrs["keypoint_review_status"]["state"])
        return real(session, intended, current)

    monkeypatch.setattr(apply_mod, "_write_intended_rows", spy)
    _apply(store, runtime, module, "apply-1")
    assert seen == ["needs_review"]


def test_a_partial_tasks_own_approval_is_withdrawn_when_the_run_is_not_approved(staged):
    """The task covers some rows and recorded approved; the run waits on other rows."""
    store, runtime, module = staged
    rows = [int(row) for row in np.asarray(runtime.task_roi_indices).tolist()]
    store.upsert_task(
        task_id="task-a", recording_id="recording-a", workflow_kind="keypoints",
        run_name=str(runtime.review_session.refined_run),
        scope={"zarr_path": str(runtime.review_session.zarr_path),
               "refined_run": str(runtime.review_session.refined_run), "target_roi_indices": rows[:1]},
    )
    held = apply_keypoint_review_status(
        store, runtime, module, state="approved", method="manual", intended_use="training",
        reviewer="alice", notes=None,
    )
    if held.get("changed"):
        pytest.skip("this fixture's task covers the whole run")
    assert _status(runtime) is None and module.review_writes == []
    _stage(store, runtime, _moved())
    result = _apply(store, runtime, module, "apply-1")
    reopened = result["review_reopened"]
    assert reopened["run_state_before"] is None and reopened["task_state_before"] == "approved"
    assert reopened["approved_by"] is None
    assert _status(runtime)["state"] == "needs_review"
    from fisheye.labeling.partial_task_review import runtime_task_review_scope

    assert runtime_task_review_scope(store, runtime, workflow_kind="keypoints")["state"] == "needs_review"


def test_direct_use_needs_changed_rows_and_an_approval(staged):
    store, runtime, module = staged
    assert reopen_keypoint_review_after_edit(store, runtime, module, changed_rows=[], source="x") is None
    assert reopen_keypoint_review_after_edit(store, runtime, module, changed_rows=[0], source="x") is None
    runtime.review_session.refined.attrs["keypoint_review_status"] = dict(APPROVED)
    runtime.review_session.immutable_base = True
    assert reopen_keypoint_review_after_edit(store, runtime, module, changed_rows=[0], source="x") is None
    runtime.review_session.immutable_base = False
    reopened = reopen_keypoint_review_after_edit(
        store, runtime, module, changed_rows=[3, 1, 1], source="admin correction", user="admin-a")
    assert reopened["changed_rows"] == [1, 3] and module.review_writes[-1]["reviewer"] == "admin-a"
    assert module.review_writes[-1]["notes"] == (
        "keypoint edit applied after approval (admin correction, 2 row(s) changed)")


def test_the_real_backend_on_a_real_store(tmp_path):
    """Approve a mask-derived version, move a point, Apply: the stored state says needs review."""
    scratch = tmp_path / "scratch"; scratch.mkdir()
    path = build_native_store(tmp_path / "review.zarr", with_pose=False)
    result = native.generate_native_mask_review(
        archive=path, version="v1", scratch_root=scratch, mask_run="masks", head_source="masks", apply=True)
    pose_rel = result["paths"]["pose_edit"]
    store = LabelingStore(tmp_path / "labeling.sqlite")
    try:
        store.initialize()
        store.assign_recording(recording_id="native", assignee_user="alice", assigned_by="alice")
        task = next(t for t in result["tasks"] if t["workflow_kind"] == "keypoints")
        store.upsert_task(**task, actor_user="alice")
        lease = store.create_session(task_id=task["task_id"], user="alice", ttl_seconds=600)
        runtime = _get_keypoint_runtime(SimpleNamespace(keypoint_sessions={}), store.get_session(lease.session_id))
        approved = apply_keypoint_review_status(
            store, runtime, backend, state="approved", method="manual", intended_use="training",
            reviewer="alice", notes=None)
        assert approved["changed"] is True
        assert zarr.open_group(str(path), mode="r", use_consolidated=False)[pose_rel].attrs[
            "keypoint_review_status"]["state"] == "approved"

        roi = int(np.asarray(runtime.review_session.failures)[0])
        runtime.position = 0
        points = np.asarray(runtime.review_session.kp_roi_arr[roi], dtype=np.float64).copy()
        points[0] = points[0] + [1.0, 1.0]
        # A masks-head version leaves the fin points for a person to place.
        unplaced = ~np.isfinite(points).all(axis=1)
        points[unplaced] = [[10.0 + 3 * index, 12.0] for index in range(int(unplaced.sum()))]
        _stage(store, runtime, points)
        applied = _apply(store, runtime, backend, "apply-real")
        assert applied["canonical_zarr_mutated"] is True
        assert applied["review_reopened"]["run_state_before"] == "approved"
        assert applied["review_reopened"]["changed_rows"] == [roi]
        status = zarr.open_group(str(path), mode="r", use_consolidated=False)[pose_rel].attrs["keypoint_review_status"]
        assert (status["state"], status["method"], status["intended_use"], status["reviewer"]) == (
            "needs_review", REOPENED_METHOD, "training", "alice")
        assert "apply apply-real, 1 row(s) changed" in status["notes"]
        stored = zarr.open_group(str(path), mode="r", use_consolidated=False)[pose_rel]
        np.testing.assert_allclose(np.asarray(stored["keypoints_roi"][roi, 0]), points[0])
    finally:
        store.close()


# --- the admin correction, through its route, on a real store ---------------------


def _admin_store(tmp_path):
    """A mask-derived keypoint version with one task, completed, and the run approved."""

    scratch = tmp_path / "scratch"; scratch.mkdir()
    path = build_native_store(tmp_path / "review.zarr", with_pose=False)
    result = native.generate_native_mask_review(
        archive=path, version="v1", scratch_root=scratch, mask_run="masks", head_source="masks", apply=True)
    pose_rel = result["paths"]["pose_edit"]
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.initialize()
    store.upsert_labeling_user(user_id="alice", status="active")
    store.assign_recording(recording_id="native", assignee_user="alice", assigned_by="alice")
    task = next(t for t in result["tasks"] if t["workflow_kind"] == "keypoints")
    store.upsert_task(**{**task, "state": "complete"}, actor_user="alice")
    return path, pose_rel, store, task


def _approve_run(path, pose_rel):
    session = backend.resolve_review_session(str(path), refined_run=pose_rel.split("/")[-1], include_all=True)
    backend.apply_review_status(
        session, state="approved", method="manual", intended_use="training", reviewer="alice")


def _stored_status(path, pose_rel):
    return dict(zarr.open_group(str(path), mode="r", use_consolidated=False)[pose_rel].attrs[
        "keypoint_review_status"])


def _correct(base, task, roi, points):
    from tests.unit.fisheye.test_labeling_web_routes import _json_request

    return _json_request(
        base, "/api/admin/keypoint-corrections", method="POST",
        payload={"task_id": task["task_id"], "roi_idx": roi, "points": points},
    )


def _full_points(path, pose_rel, roi):
    """The row's points with the fin points, which a masks-head version leaves unplaced, placed."""

    points = np.asarray(
        zarr.open_group(str(path), mode="r", use_consolidated=False)[pose_rel]["keypoints_roi"][roi],
        dtype=np.float64).copy()
    unplaced = ~np.isfinite(points).all(axis=1)
    points[unplaced] = [[10.0 + 3 * index, 12.0] for index in range(int(unplaced.sum()))]
    return points


def test_an_admin_correction_the_writer_refuses_leaves_the_approval_as_it_was(tmp_path):
    """It used to reopen first: the refused correction left the run at needs review with nothing written."""
    from tests.unit.fisheye.test_labeling_web_routes import _running_server

    path, pose_rel, store, task = _admin_store(tmp_path)
    try:
        _approve_run(path, pose_rel)
        approved = _stored_status(path, pose_rel)
        roi = 0
        incomplete = _full_points(path, pose_rel, roi).tolist()
        incomplete[0] = [None, None]
        wrong_shape = _full_points(path, pose_rel, roi).tolist()[:-1]
        with _running_server(store, user="admin", admin_users=("admin",)) as base:
            for points in (incomplete, wrong_shape):
                status, out = _correct(base, task, roi, points)
                assert status == 400, out
                assert _stored_status(path, pose_rel) == approved
        assert store.list_events(task_id=task["task_id"], event_type="keypoint_review_reopened_by_edit") == []
        assert store.list_events(task_id=task["task_id"], event_type="admin_save_keypoint_correction") == []
    finally:
        store.close()


def test_an_admin_correction_reopens_on_any_change_of_the_stored_row_not_only_of_the_points(tmp_path):
    """The same points saved on a row nobody saved by hand change what is stored for it."""
    from tests.unit.fisheye.test_labeling_web_routes import _running_server

    from fisheye.labeling.web_keypoint_checkpoints import _row_state_documents

    path, pose_rel, store, task = _admin_store(tmp_path)
    run_name = pose_rel.split("/")[-1]

    def row_state(roi):
        session = backend.resolve_review_session(str(path), refined_run=run_name, include_all=True)
        return _row_state_documents(session, [roi])[roi]

    try:
        roi = 0
        points = _full_points(path, pose_rel, roi).tolist()
        with _running_server(store, user="admin", admin_users=("admin",)) as base:
            # Not approved yet: the first correction writes the row and reopens nothing.
            status, out = _correct(base, task, roi, points)
            assert status == 200 and out["review_reopened"] is None, out
            _approve_run(path, pose_rel)
            approved = _stored_status(path, pose_rel)

            # The same points again: the stored row does not change, and the approval stands.
            before = row_state(roi)
            status, out = _correct(base, task, roi, points)
            assert status == 200 and out["review_reopened"] is None, out
            assert row_state(roi) == before and _stored_status(path, pose_rel) == approved

            # Another row, never saved by hand, given exactly the points it holds where they
            # are placed: the points of the placed keypoints are identical, the stored row is not.
            other = 1
            same = _full_points(path, pose_rel, other).tolist()
            before = row_state(other)
            status, out = _correct(base, task, other, same)
            assert status == 200, out
            assert row_state(other) != before
            assert out["review_reopened"]["run_state_before"] == "approved"
            assert out["review_reopened"]["changed_rows"] == [other]
        status_now = _stored_status(path, pose_rel)
        assert (status_now["state"], status_now["method"]) == ("needs_review", REOPENED_METHOD)
        (event,) = store.list_events(task_id=task["task_id"], event_type="keypoint_review_reopened_by_edit")
        assert event["before"]["keypoint_review_status"] == approved
    finally:
        store.close()
