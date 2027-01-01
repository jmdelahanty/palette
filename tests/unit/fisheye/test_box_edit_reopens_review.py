"""A saved box edit that changes an approved box set puts its review back to needs review.

The set's labels are its box rows and its per-frame reviewed-negative
decisions. Saving identical boxes, or editing a set that is not approved,
changes no review state.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import zarr

from fisheye.labeling.assignment_store import LabelingStore
from fisheye.shared.refined_detect_curation import write_curated_refined_detect_surfaces
from fisheye.shared.zarr.detect_frame_decisions import set_detect_frame_negative
from fisheye.tune import detect_review_backend as backend
from tests.unit.fisheye.test_detect_review_backend import _make_root
from tests.unit.fisheye.test_labeling_web_routes import _json_request, _running_server

RUN = "refined_multi"
BOXES = [[0.2, 0.2, 0.2, 0.2], [0.6, 0.2, 0.2, 0.2], [0.4, 0.7, 0.2, 0.2]]
APPROVED = {
    "state": "approved", "method": "manual", "intended_use": "training",
    "timestamp": "2026-12-22T05:57:30+00:00", "timestamp_utc": "2026-12-22T05:57:30+00:00",
    "resolved_group": "refined", "reviewer": "acceptor", "notes": "accepted",
}
# Frame 0 as stored: both boxes, by their stable keys.
SAME = [
    {"instance_key": "101", "bbox_norm": BOXES[0], "class_id": 0},
    {"instance_key": "102", "bbox_norm": BOXES[1], "class_id": 0},
]


@pytest.fixture
def box_store(tmp_path, monkeypatch):
    """Three frames: frame 0 has two boxes, frame 1 none, frame 2 one."""

    zarr_path = tmp_path / "boxes.zarr"
    root = zarr.open_group(str(zarr_path), mode="w")
    root.attrs.update({"width": 100, "height": 80, "total_frames": 3, "recording_id": "rec-a"})
    raw = root.create_group("raw_video")
    raw.attrs["original_resolution"] = [80, 100]
    raw.create_array("images_ds", data=np.zeros((3, 80, 100), dtype=np.uint8))
    detect = root.create_group("detect_runs").create_group("detect_001")
    detect.create_array("instance_key", data=np.asarray([101, 102], dtype=np.uint64))
    refined = root.create_group("refined_detect_runs").create_group(RUN)
    refined.attrs["source_detect_run"] = "detect_001"
    boxes = np.asarray(BOXES, dtype=np.float64)
    write_curated_refined_detect_surfaces(
        root, zarr_path=zarr_path, refined_run_name=RUN,
        instance_frame_indices=np.asarray([0, 0, 2], dtype=np.int32),
        instance_bbox_norm_coords=boxes,
        instance_source_kind_labels=["raw_detect", "raw_detect", "manual"],
        instance_reason_labels=["clean", "clean", "manual_correction"],
        instance_source_detect_row_index=np.asarray([0, 1, -1], dtype=np.int32),
        instance_manual_edit_flags=np.asarray([False, False, True], dtype=bool),
        instance_confidence_scores=np.asarray([0.9, 0.8, 1.0], dtype=np.float32),
        instance_class_ids=np.asarray([0, 0, 0], dtype=np.int32),
        source_detection_source_detect_row_index=np.asarray([0, 1], dtype=np.int32),
        source_detection_frame_indices=np.asarray([0, 0], dtype=np.int32),
        source_detection_bbox_norm_coords=boxes[:2],
        source_detection_decision_labels=["accepted", "accepted"],
        source_detection_reason_labels=["clean", "clean"],
        source_detection_confidence_scores=np.asarray([0.9, 0.8], dtype=np.float32),
        source_detection_class_ids=np.asarray([0, 0], dtype=np.int32),
        source_detection_instance_key=np.asarray([101, 102], dtype=np.uint64),
    )
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    return zarr_path


def _status(zarr_path):
    run = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)[f"refined_detect_runs/{RUN}"]
    return run.attrs.get("detect_review_status")


def _approve(zarr_path, status=APPROVED):
    run = zarr.open_group(str(zarr_path), mode="r+", use_consolidated=False)[f"refined_detect_runs/{RUN}"]
    run.attrs["detect_review_status"] = dict(status)


def _stored_boxes(zarr_path):
    instances = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)[
        f"refined_detect_runs/{RUN}/instances"
    ]
    return (
        np.asarray(instances["frame_indices"][:]).tolist(),
        np.asarray(instances["bbox_norm_coords"][:], dtype=np.float32).round(4).tolist(),
    )


def _session(zarr_path, user="alice"):
    session = backend.resolve_review_context(str(zarr_path), refined_run=RUN, include_all=True)
    session.edit_user = user
    return session


def _position(session, frame):
    return int(np.flatnonzero(np.asarray(session.review_rows) == frame)[0])


MOVED = [{**SAME[0], "bbox_norm": [0.25, 0.25, 0.2, 0.2]}, SAME[1]]
EDITS = {
    "moved": (MOVED, {"added": 0, "updated": 1, "removed": 0}),
    "added": (SAME + [{"instance_key": None, "bbox_norm": [0.8, 0.6, 0.1, 0.1], "class_id": 0}],
              {"added": 1, "updated": 0, "removed": 0}),
    "removed": (SAME[:1], {"added": 0, "updated": 0, "removed": 1}),
    "class_only": ([{**SAME[0], "class_id": 1}, SAME[1]], {"added": 0, "updated": 1, "removed": 0}),
}


@pytest.mark.parametrize("edit", sorted(EDITS))
def test_an_edit_that_changes_boxes_reopens_an_approved_set(box_store, edit):
    detections, counts = EDITS[edit]
    _approve(box_store)
    session = _session(box_store)
    result = backend.apply_detection_collection(session, position=_position(session, 0), detections=detections)
    assert {key: result[key] for key in counts} == counts
    assert result["review_reopened"] == {
        "state": "needs_review", "method": "reopened_by_box_edit", "frame_idx": 0, **counts,
        "frame_decision_changed": False, "approved_by": "acceptor", "approved_method": "manual",
        "approved_at_utc": APPROVED["timestamp_utc"],
    }
    status = _status(box_store)
    assert (status["state"], status["method"], status["intended_use"]) == (
        "needs_review", "reopened_by_box_edit", "training")
    assert status["reviewer"] == "alice"
    assert status["notes"].startswith("box edit saved after approval (frame 0: ")
    assert status["authoritative_approval"] == {"attempted": False, "reason": "review_state_not_approved"}
    # The approval that was withdrawn is kept whole inside the new status.
    assert status["previous_review_status"] == APPROVED
    # A further edit on the reopened set records nothing new.
    again = backend.apply_detection_collection(session, position=_position(session, 2), detections=[])
    assert again["removed"] == 1 and again["review_reopened"] is None
    assert _status(box_store) == status


def test_saving_identical_boxes_leaves_an_approved_set_approved(box_store):
    _approve(box_store)
    session = _session(box_store)
    before = _stored_boxes(box_store)
    result = backend.apply_detection_collection(session, position=_position(session, 0), detections=SAME)
    assert (result["added"], result["updated"], result["removed"]) == (0, 0, 0)
    assert result["review_reopened"] is None
    assert _status(box_store) == APPROVED and _stored_boxes(box_store) == before


@pytest.mark.parametrize("status", [None, {**APPROVED, "state": "needs_review"}, {**APPROVED, "state": "pending"}])
def test_an_edit_on_a_set_that_is_not_approved_changes_no_review_state(box_store, status):
    if status is not None:
        _approve(box_store, status)
    session = _session(box_store)
    result = backend.apply_detection_collection(session, position=_position(session, 0), detections=MOVED)
    assert result["updated"] == 1 and result["review_reopened"] is None
    assert _status(box_store) == status


def test_marking_a_frame_negative_reopens_and_marking_it_again_does_not(box_store):
    _approve(box_store)
    session = _session(box_store)
    result = backend.apply_negative_frame_decision(session, position=_position(session, 1))
    assert result["review_reopened"]["frame_decision_changed"] is True
    assert (result["review_reopened"]["frame_idx"], result["review_reopened"]["added"]) == (1, 0)
    assert _status(box_store)["state"] == "needs_review"
    assert "frame 1: frame decision changed" in _status(box_store)["notes"]
    # Accepted again; the same mark again changes nothing stored.
    _approve(box_store)
    session = _session(box_store)
    again = backend.apply_negative_frame_decision(session, position=_position(session, 1))
    assert again["review_reopened"] is None and _status(box_store) == APPROVED
    # A box saved on that frame clears its negative decision: both change.
    box = [{"instance_key": None, "bbox_norm": [0.5, 0.5, 0.1, 0.1], "class_id": 0}]
    result = backend.apply_detection_collection(session, position=_position(session, 1), detections=box)
    assert result["review_reopened"]["added"] == 1 and result["review_reopened"]["frame_decision_changed"] is True


def test_clearing_a_negative_decision_alone_reopens(box_store):
    """Identical boxes saved on a frame that also carries a negative decision clear the decision."""
    root = zarr.open_group(str(box_store), mode="r+", use_consolidated=False)
    set_detect_frame_negative(root, source_refined_detect_run=RUN, n_frames=3, frame_index=0)
    _approve(box_store)
    session = _session(box_store)
    result = backend.apply_detection_collection(session, position=_position(session, 0), detections=SAME)
    assert (result["added"], result["updated"], result["removed"]) == (0, 0, 0)
    assert result["review_reopened"]["frame_decision_changed"] is True
    assert _status(box_store)["state"] == "needs_review"


def test_an_approval_written_by_another_process_during_the_session_is_seen_and_kept(box_store):
    """The session was opened before the set was accepted; its own handle is stale."""
    session = _session(box_store)
    assert session.refined_run.attrs.get("detect_review_status") is None
    _approve(box_store)  # another handle, as the acceptance step would
    run = zarr.open_group(str(box_store), mode="r+", use_consolidated=False)[f"refined_detect_runs/{RUN}"]
    run.attrs["detect_review_box_binding"] = {"written": "at acceptance"}
    run.attrs["operations"] = ["from_scratch_start"]
    result = backend.apply_detection_collection(session, position=_position(session, 0), detections=MOVED)
    assert result["review_reopened"]["approved_by"] == "acceptor"
    assert _status(box_store)["state"] == "needs_review"
    # What acceptance wrote beside the status is neither dropped nor edited.
    stored = zarr.open_group(str(box_store), mode="r", use_consolidated=False)[f"refined_detect_runs/{RUN}"]
    assert stored.attrs["detect_review_box_binding"] == {"written": "at acceptance"}
    # The run's operations list is left as it was: the from-scratch box check
    # requires it to be exactly what the start wrote, so an edited run can be
    # approved again.
    assert stored.attrs["operations"] == ["from_scratch_start"]


def test_an_unknown_negative_reason_is_refused_before_anything_changes(box_store):
    _approve(box_store)
    session = _session(box_store)
    with pytest.raises(ValueError, match="Negative frame reason"):
        backend.apply_negative_frame_decision(session, position=_position(session, 1), reason="because")
    assert _status(box_store) == APPROVED


def test_the_review_is_reopened_before_the_boxes_are_written(box_store, monkeypatch):
    """A failed write leaves an unchanged set waiting for review, never a changed set approved."""
    _approve(box_store)
    session = _session(box_store)
    before = _stored_boxes(box_store)

    def fail(*_args, **_kwargs):
        assert _status(box_store)["state"] == "needs_review"
        raise OSError("disk full")

    monkeypatch.setattr(backend.detect_review_mod, "_write_dense_curated_edit_payload", fail)
    with pytest.raises(OSError, match="disk full"):
        backend.apply_detection_collection(session, position=_position(session, 0), detections=MOVED)
    assert _status(box_store)["state"] == "needs_review" and _stored_boxes(box_store) == before


def test_a_single_box_edit_on_a_frame_axis_run_follows_the_same_rule(monkeypatch):
    root = _make_root()
    monkeypatch.setattr(backend, "open_zarr_group_direct", lambda *_args, **_kwargs: root)
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    refined = root["refined_detect_runs"]["refined_detect_001"]
    session = backend.resolve_review_context("/tmp/example.zarr")
    session.edit_user = "alice"

    refined.attrs["detect_review_status"] = dict(APPROVED)
    first = backend.apply_manual_edit(session, position=0, bbox_norm=[0.5, 0.5, 0.25, 0.5])
    assert first["review_reopened"]["state"] == "needs_review"
    assert first["review_reopened"]["added"] + first["review_reopened"]["updated"] == 1
    assert refined.attrs["detect_review_status"]["state"] == "needs_review"
    assert refined.attrs["detect_review_status"]["reviewer"] == "alice"

    refined.attrs["detect_review_status"] = dict(APPROVED)
    same = backend.apply_manual_edit(session, position=0, bbox_norm=[0.5, 0.5, 0.25, 0.5])
    assert same["review_reopened"] is None
    assert refined.attrs["detect_review_status"] == APPROVED
    # The same box saved with another class is a changed label.
    session.manual_class_id = int(session.manual_class_id) + 1
    other_class = backend.apply_manual_edit(session, position=0, bbox_norm=[0.5, 0.5, 0.25, 0.5])
    assert other_class["review_reopened"]["updated"] == 1
    # Approved again and edited again: the kept status is the latest approval only.
    refined.attrs["detect_review_status"] = {
        **APPROVED, "previous_review_status": {"state": "approved", "reviewer": "earlier"}}
    assert backend.apply_manual_edit(session, position=0, bbox_norm=[0.4, 0.5, 0.25, 0.5])["review_reopened"]
    assert refined.attrs["detect_review_status"]["previous_review_status"] == APPROVED
    refined.attrs["detect_review_status"] = dict(APPROVED)
    cleared = backend.apply_manual_edit(session, position=0, bbox_norm=None)
    assert cleared["review_reopened"]["removed"] == 1
    assert refined.attrs["detect_review_status"]["state"] == "needs_review"


def test_the_labeling_app_reports_and_records_the_reopen(box_store, tmp_path):
    """The box editor's own routes: the save result, the audit event and the stored state."""
    _approve(box_store)
    store = LabelingStore(tmp_path / "labeling.sqlite")
    try:
        store.initialize()
        store.assign_recording(recording_id="rec-a", assignee_user="alice")
        store.upsert_task(
            task_id="box-task", recording_id="rec-a", workflow_kind="detect_training", run_name=RUN,
            scope={"zarr_path": str(box_store), "refined_run": RUN, "include_all": True},
        )
        lease = store.create_session(task_id="box-task", user="alice", ttl_seconds=600)
        route = f"/api/sessions/{lease.session_id}/detect"
        with _running_server(store, user="alice") as base:
            status, nav = _json_request(base, route + "/nav", method="POST", payload={"position": 0})
            assert status == 200, nav
            status, same = _json_request(base, route + "/save", method="POST", payload={
                "detections": SAME, "advance": False, "target_token": nav["state"]["target_token"]})
            assert status == 200, same
            assert same["result"]["review_reopened"] is None and _status(box_store) == APPROVED
            status, moved = _json_request(base, route + "/save", method="POST", payload={
                "detections": MOVED, "advance": False, "target_token": same["state"]["target_token"]})
            assert status == 200, moved
            reopened = moved["result"]["review_reopened"]
            assert reopened["state"] == "needs_review" and reopened["updated"] == 1 and reopened["frame_idx"] == 0
            assert _status(box_store)["state"] == "needs_review" and _status(box_store)["reviewer"] == "alice"

            _approve(box_store)  # accepted again, outside the labeling app
            status, nav = _json_request(base, route + "/nav", method="POST", payload={"position": 1})
            assert status == 200, nav
            status, negative = _json_request(base, route + "/mark-negative", method="POST", payload={
                "reason": "subject_outside_dish", "advance": False, "target_token": nav["state"]["target_token"]})
            assert status == 200, negative
            assert negative["result"]["review_reopened"]["frame_decision_changed"] is True
            assert _status(box_store)["state"] == "needs_review"
        saves = store.list_events(event_type="save_detect_bbox", limit=10)
        recorded = sorted(json.dumps(event["after"].get("review_reopened"), sort_keys=True) for event in saves)
        assert recorded == sorted(["null", json.dumps(reopened, sort_keys=True)])
        (marked,) = store.list_events(event_type="mark_detect_frame_negative", limit=10)
        assert marked["after"]["review_reopened"]["frame_decision_changed"] is True
    finally:
        store.close()
