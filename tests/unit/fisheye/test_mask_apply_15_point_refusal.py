"""A mask Apply on a store whose bound keypoint version is the 15-point layout.

The tail refresh builds no successor for that layout. When the head points
came from masks the mask-head refusal is recorded; for a keypoints-head or a
recovered version the layout refusal is recorded here, before any task is
closed, so the Apply's derived effects complete and its task can be finished.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.labeling import web
from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.web_mask_tail_refresh import refresh_training_tail_after_mask_apply
from fisheye.labeling.web_subject_mask_apply_state import (
    TAIL_REFRESH_LAYOUT_REFUSED,
    TAIL_REFRESH_MASK_HEAD_REFUSED,
    TAIL_SUCCESSOR_EVENT,
    tail_successor_offer,
)
from fisheye.training.mask_derivation_currency import OUTDATED, check_mask_derivation
from fisheye.training.mask_tail_apply_refresh import NO_FINS_LAYOUT_REFUSAL
from fisheye.training.mask_tail_keypoints import NO_FINS_SCHEMA_NAME
from fisheye.training.recover_merged_subject_masks import recover_subject_masks
from tests.integration.fisheye.test_recover_merged_subject_masks import sources  # noqa: F401
from tests.unit.fisheye.native_mask_head_fixtures import build_native_store
from tests.unit.fisheye.test_labeling_web_routes import _running_server
from tests.unit.fisheye.test_mask_tail_15_point_layout import (  # noqa: F401  (fixtures)
    _assert_run_unchanged,
    _run_arrays,
    _runs_on_disk,
    generate,
    scratch,
)
from tests.unit.fisheye.test_web_mask_tail_apply_integration import request

def _root(path, mode="r"):
    return zarr.open_group(str(path), mode=mode, use_consolidated=False)


def _edit_body(path, mask_rel, row):
    """What a body-mask Apply leaves behind: changed pixels and the next revision."""
    mask = _root(path, "a")[mask_rel]
    channel = list(mask.attrs["mask_labels"]).index("subject_body")
    body = np.asarray(mask["masks_roi"][row, channel])
    body[60, 64:80] = 1
    mask["masks_roi"][row, channel] = body
    mask.attrs["edit_revision"] = 1


def _mask_runtime(path, mask_rel, recording_id):
    root = _root(path, "a")
    return SimpleNamespace(
        root=root, zarr_path=str(path), task_id="mask-task", recording_id=recording_id,
        user="alice", component_name="subject_body",
        refined=SimpleNamespace(group=root[mask_rel], run_name=mask_rel.split("/")[1]),
    )


def _labeling_store(tmp_path, path, result, recording_id):
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.initialize()
    store.assign_recording(recording_id=recording_id, assignee_user="alice", assigned_by="alice")
    pose_task = next(t for t in result["tasks"] if t["workflow_kind"] == "keypoints")
    store.upsert_task(**pose_task, actor_user="alice")
    mask_run = result["paths"]["mask_edit"].split("/")[1]
    store.upsert_task(
        recording_id=recording_id, task_id="mask-task", workflow_kind="subject_mask_component",
        run_name=mask_run, component_name="subject_body",
        scope={"zarr_path": str(path), "refined_run": mask_run},
    )
    return store, pose_task["task_id"]


def _check_recorded_refusal(store, runtime, path, result, pose_task_id, row):
    """Refresh twice: one recorded refusal, nothing closed, nothing written."""
    pose_rel = result["paths"]["pose_edit"]
    before, runs_before = _run_arrays(path, pose_rel), _runs_on_disk(path)
    pose_events = store.list_events(task_id=pose_task_id, limit=100)

    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="body-apply", expected_mask_revision=1
    )
    assert offer["tail_refresh_status"] == TAIL_REFRESH_LAYOUT_REFUSED
    assert offer["tail_refresh_detail"] == NO_FINS_LAYOUT_REFUSAL
    assert offer["tail_refresh_mask_revision"] == 1
    # The paired keypoint task was never closed and reopened: its history is unchanged.
    assert store.get_task(pose_task_id)["state"] == "pending"
    assert store.list_events(task_id=pose_task_id, limit=100) == pose_events
    assert _runs_on_disk(path) == runs_before
    _assert_run_unchanged(path, pose_rel, before)

    # A retry of the same Apply and a reload both return the recorded refusal.
    assert refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="body-apply", expected_mask_revision=1
    ) == offer
    assert tail_successor_offer(store, runtime) == offer
    assert len(store.list_events(task_id="mask-task", event_type=TAIL_SUCCESSOR_EVENT, limit=10)) == 1
    assert store.list_events(task_id=pose_task_id, limit=100) == pose_events

    # The version reads outdated for the edited row instead of being rewritten.
    # (The re-approval answer is judged on the rows a real Apply changed; the
    # HTTP test below covers it.)
    check = check_mask_derivation(_root(path), pose_rel.split("/")[1])
    assert check.status == OUTDATED and [r.roi_idx for r in check.outdated_rows] == [row]
    return offer


def test_a_keypoints_head_15_point_version_records_the_layout_refusal(tmp_path, scratch):  # noqa: F811
    path = build_native_store(tmp_path / "native.zarr")
    result = generate(
        path, "k15", keypoint_run="pose", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    _edit_body(path, result["paths"]["mask_edit"], 0)
    store, pose_task_id = _labeling_store(tmp_path, path, result, "native")
    try:
        runtime = _mask_runtime(path, result["paths"]["mask_edit"], "native")
        _check_recorded_refusal(store, runtime, path, result, pose_task_id, 0)
    finally:
        store.close()


def test_a_recovered_15_point_version_records_the_layout_refusal(sources, tmp_path):  # noqa: F811
    archive, merged = sources
    result = recover_subject_masks(
        archive=archive, merged=merged, version="r15", scratch_root=tmp_path,
        pose_schema=NO_FINS_SCHEMA_NAME, apply=True,
    )
    recording_id = str(result["tasks"][0]["recording_id"])
    _edit_body(archive, result["paths"]["mask_edit"], 0)
    store, pose_task_id = _labeling_store(tmp_path, archive, result, recording_id)
    try:
        runtime = _mask_runtime(archive, result["paths"]["mask_edit"], recording_id)
        _check_recorded_refusal(store, runtime, archive, result, pose_task_id, 0)
    finally:
        store.close()


def test_a_refusal_recorded_for_the_other_head_source_is_a_conflict(tmp_path, scratch):  # noqa: F811
    """Each refusal status is accepted only on the kind of run that can produce it."""
    path = build_native_store(tmp_path / "native.zarr")
    result = generate(
        path, "k15", keypoint_run="pose", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    _edit_body(path, result["paths"]["mask_edit"], 0)
    store, _pose_task_id = _labeling_store(tmp_path, path, result, "native")
    try:
        runtime = _mask_runtime(path, result["paths"]["mask_edit"], "native")
        store.record_event(
            task_id="mask-task", recording_id="native", user="alice",
            event_type=TAIL_SUCCESSOR_EVENT, target={"apply_id": "body-apply"},
            after={
                "source_mask_run": f"refined_subject_masks_runs/{runtime.refined.run_name}",
                "tail_refresh": {
                    "tail_refresh_status": TAIL_REFRESH_MASK_HEAD_REFUSED,
                    "tail_refresh_detail": "head points came from masks",
                    "tail_refresh_mask_revision": 1,
                },
            },
        )
        with pytest.raises(RuntimeError, match="conflicting source binding"):
            tail_successor_offer(store, runtime, apply_id="body-apply", expected_mask_revision=1)
    finally:
        store.close()


def test_http_mask_apply_on_a_keypoints_head_15_point_store_completes_its_effects(tmp_path, scratch):  # noqa: F811
    """The whole Apply through the editor's routes: effects complete, the task can be finished."""
    path = build_native_store(tmp_path / "native.zarr")
    result = generate(
        path, "k15", keypoint_run="pose", pose_schema=NO_FINS_SCHEMA_NAME, apply=True, scratch=scratch
    )
    mask_rel, pose_rel = result["paths"]["mask_edit"], result["paths"]["pose_edit"]
    pose_run = pose_rel.split("/")[1]
    store, pose_task_id = _labeling_store(tmp_path, path, result, "native")
    store.upsert_labeling_user(user_id="alice", status="active")
    session = store.create_session(task_id="mask-task", user="alice")
    route = f"/api/sessions/{session.session_id}/subject-mask"
    mask = _root(path)[mask_rel]
    channel = list(mask.attrs["mask_labels"]).index("subject_body")
    changed = np.asarray(mask["masks_roi"][1, channel]).copy()
    changed[60, 64:80] = 1
    pose_before, runs_before = _run_arrays(path, pose_rel), _runs_on_disk(path)
    pose_events = store.list_events(task_id=pose_task_id, limit=100)
    try:
        with _running_server(store, user="alice") as base:
            status, nav = request(base, route + "/nav", {"position": 1})
            assert status == 200, nav
            status, saved = request(base, route + "/save", {
                "mask": web._raw_array_payload(changed), "target_token": nav["state"]["target_token"],
            })
            assert status == 200, saved
            status, applied = request(base, route + "/apply", {
                "apply_id": "body-apply", "target_token": saved["state"]["target_token"],
            })
            assert status == 200, applied
            revision = applied["result"]["edit_revision_after"]
            for offer in (applied["result"], applied["state"]["tail_refresh"]):
                assert offer["tail_refresh_status"] == TAIL_REFRESH_LAYOUT_REFUSED
                assert offer["tail_refresh_detail"] == NO_FINS_LAYOUT_REFUSAL
                assert offer["tail_refresh_mask_revision"] == revision
            assert store.count_pending_session_checkpoint_apply_effects(task_id="mask-task") == 0
            guard = applied["state"]["component_review_completion_guard"]
            assert guard["pending_apply_effect_count"] == 0
            assert guard["not_ready_reason"] != "pending_apply_effects"
        # A fresh server shows the same notice, and replaying the Apply changes nothing.
        with _running_server(store, user="alice") as base:
            status, state = request(base, route + "/state")
            assert status == 200, state
            assert state["state"]["tail_refresh"] == applied["state"]["tail_refresh"]
            (unapproved,) = state["state"]["tail_refresh"]["tail_refresh_outdated_unapproved"]
            assert unapproved["refined_run"] == pose_run and unapproved["outdated_row_count"] == 1
            status, replay = request(base, route + "/apply", {
                "apply_id": "body-apply", "target_token": state["state"]["target_token"],
            })
            assert status == 200, replay
            assert replay["result"]["tail_refresh_status"] == TAIL_REFRESH_LAYOUT_REFUSED
            # With the effects complete the task finishes once its review is set.
            status, reviewed = request(base, route + "/review-status", {
                "state": "approved", "target_token": state["state"]["target_token"],
            })
            assert status == 200, reviewed
            status, done = request(base, f"/api/sessions/{session.session_id}/complete", {})
            assert status == 200, done
        assert store.get_task("mask-task")["state"] == "complete"
        assert store.get_task(pose_task_id)["state"] == "pending"
        assert store.list_events(task_id=pose_task_id, limit=100) == pose_events
        assert len(store.list_tasks(recording_id="native")) == 2  # no successor task
    finally:
        store.close()
    current = _root(path)
    np.testing.assert_array_equal(current[mask_rel]["masks_roi"][1, channel], changed)
    _assert_run_unchanged(path, pose_rel, pose_before)
    assert _runs_on_disk(path) == runs_before  # no successor version
