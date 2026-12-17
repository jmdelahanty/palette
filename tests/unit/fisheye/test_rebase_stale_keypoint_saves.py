"""Operator re-save of keypoint saves made stale by a repair under them."""

from __future__ import annotations

import json

import numpy as np
import pytest

from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.rebase_stale_keypoint_saves import (
    EVENT_TYPE,
    RebaseRefused,
    main,
    rebase,
    rebase_plan,
)
from tests.unit.fisheye.test_labeling_web_routes import _running_server
from tests.unit.fisheye.test_mask_tail_apply_refresh import reviewed_archive  # noqa: F401
from tests.unit.fisheye.test_web_mask_tail_apply_integration import request


@pytest.fixture
def saved(reviewed_archive, tmp_path):  # noqa: F811 (the imported fixture)
    """A keypoint task with one saved, unapplied row."""

    path, root, initial = reviewed_archive
    pose_path = initial["paths"]["pose_edit"]
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.upsert_labeling_user(user_id="reviewer", status="active")
    store.assign_recording(
        recording_id="rec", assignee_user="reviewer", assigned_by="admin"
    )
    store.upsert_task(
        recording_id="rec",
        task_id="pose",
        workflow_kind="keypoints",
        run_name=pose_path.split("/")[1],
        scope={
            "zarr_path": str(path),
            "refined_run": pose_path.split("/")[1],
            "include_all": True,
        },
    )
    run = root[pose_path]
    points = np.asarray(run["keypoints_roi"][0], dtype=float).copy()
    points[0] += 1.5
    session = store.create_session(task_id="pose", user="reviewer")
    route = f"/api/sessions/{session.session_id}/keypoints"
    with _running_server(store, user="reviewer") as base:
        status, nav = request(base, route + "/nav", {"position": 0})
        assert status == 200, nav
        status, out = request(
            base,
            route + "/save",
            {
                "points": points.tolist(),
                "target_token": nav["state"]["target_token"],
                "advance": False,
            },
        )
        assert status == 200, out
    try:
        yield store, run, points
    finally:
        store.close()


def _apply(store):
    session = store.create_session(task_id="pose", user="reviewer")
    route = f"/api/sessions/{session.session_id}/keypoints"
    with _running_server(store, user="reviewer") as base:
        status, cur = request(base, route + "/state")
        assert status == 200, cur
        state = cur["state"]
        return request(
            base,
            route + "/apply",
            {
                "apply_id": "labeler-apply",
                "checkpoint_snapshot_sha256": state["checkpoint_snapshot_sha256"],
                "target_token": state["target_token"],
            },
        )


def test_a_stale_save_is_resaved_with_the_same_points_and_then_applies(saved, tmp_path):
    store, run, points = saved
    plan = rebase_plan(store, "pose")
    assert plan["assignee"] == "reviewer" and plan["active_rows"] == [0]
    assert plan["unfinished_applies"] == []

    # Something rewrites the row under the save: another landmark moves.
    moved = np.asarray(run["keypoints_roi"][0], dtype=float)
    moved[1] += 0.5
    run["keypoints_roi"][0] = moved
    status, out = _apply(store)
    assert status == 409 and "base row changed" in out["details"]
    np.testing.assert_raises(
        AssertionError, np.testing.assert_allclose, run["keypoints_roi"][0], points
    )

    result = rebase(
        store.path,
        "pose",
        actor="operator",
        reason="row repaired under the save",
        finish_apply=False,
        resave=True,
        backup_dir=tmp_path / "backups",
    )
    resaved = result["resaved"]
    assert [row["roi_idx"] for row in resaved] == [0] and resaved[0][
        "base_changed"
    ] is True
    assert (tmp_path / "backups").exists()
    # The points were not applied by the re-save; that stays the labeler's step.
    np.testing.assert_raises(
        AssertionError, np.testing.assert_allclose, run["keypoints_roi"][0], points
    )

    check = LabelingStore(store.path)
    try:
        events = check.list_events(task_id="pose", event_type=EVENT_TYPE)
        assert len(events) == 1 and events[0]["user"] == "operator"
        assert events[0]["after"]["reason"] == "row repaired under the save"
        assert events[0]["after"]["resaved"][0]["roi_idx"] == 0
        status, out = _apply(check)
    finally:
        check.close()
    assert status == 200 and out["result"]["applied"] is True, out
    np.testing.assert_allclose(np.asarray(run["keypoints_roi"][0]), points)


def test_dry_run_reports_and_refusals_change_nothing(saved, tmp_path, capsys):
    store, run, points = saved
    args = [
        "--store",
        str(store.path),
        "--task-id",
        "pose",
        "--actor",
        "operator",
        "--reason",
        "r",
    ]
    assert main([*args, "--resave"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["plan"]["active_rows"] == [0]
    # There is no unfinished Apply to finish.
    assert (
        main(
            [*args, "--finish-apply", "--execute", "--backup-dir", str(tmp_path / "b")]
        )
        == 2
    )
    assert (
        "Expected one unfinished Apply"
        in json.loads(capsys.readouterr().out)["refused"]
    )
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(RebaseRefused, match="Unknown task_id"):
        rebase_plan(store, "missing")
    assert store.list_events(task_id="pose", event_type=EVENT_TYPE) == []


def _mark_row(store, position, action="mark_detection_issue"):
    session = store.create_session(task_id="pose", user="reviewer")
    route = f"/api/sessions/{session.session_id}/keypoints"
    with _running_server(store, user="reviewer") as base:
        status, nav = request(base, route + "/nav", {"position": position})
        assert status == 200, nav
        status, out = request(
            base,
            route + "/action",
            {
                "action": action,
                "target_token": nav["state"]["target_token"],
                "advance": False,
            },
        )
        assert status == 200, out


def _saves(store):
    return {
        int(row["roi_idx"]): (
            str(row["checkpoint_id"]),
            json.loads(row["payload_json"])["operation"],
        )
        for row in store.conn.execute(
            "SELECT roi_idx, checkpoint_id, payload_json "
            "FROM labeling_session_checkpoints WHERE state = 'active';"
        )
    }


def test_a_stale_row_mark_is_resaved_as_the_same_mark_and_then_applies(saved, tmp_path):
    store, run, points = saved
    _mark_row(store, 1)
    before = _saves(store)
    assert {row: op for row, (_, op) in before.items()} == {
        0: "replace_points",
        1: "mark_detection_issue",
    }
    plan = rebase_plan(store, "pose")
    assert plan["active_operations"] == {"mark_detection_issue": 1, "replace_points": 1}

    # Both rows are rewritten under their saves.
    for row in (0, 1):
        moved = np.asarray(run["keypoints_roi"][row], dtype=float)
        moved[1] += 0.5
        run["keypoints_roi"][row] = moved
    status, out = _apply(store)
    assert status == 409 and "base row changed" in out["details"]

    result = rebase(
        store.path,
        "pose",
        actor="operator",
        reason="rows repaired under the saves",
        finish_apply=False,
        resave=True,
        backup_dir=tmp_path / "backups",
    )
    assert [
        (r["roi_idx"], r["operation"], r["base_changed"]) for r in result["resaved"]
    ] == [
        (0, "replace_points", True),
        (1, "mark_detection_issue", True),
    ]
    check = LabelingStore(store.path)
    try:
        after = _saves(check)
        # Same operations as before (a save keeps its id when it is re-saved);
        # nothing is applied yet.
        assert {row: op for row, (_, op) in after.items()} == {
            row: op for row, (_, op) in before.items()
        }
        status, out = _apply(check)
    finally:
        check.close()
    assert status == 200 and out["result"]["applied"] is True, out
    np.testing.assert_allclose(np.asarray(run["keypoints_roi"][0]), points)
    # The mark was applied: the marked row holds no keypoints.
    assert np.isnan(np.asarray(run["keypoints_roi"][1], dtype=float)).all()


def test_an_unknown_saved_operation_refuses_before_any_row_is_resaved(saved, tmp_path):
    store, run, points = saved
    _mark_row(store, 1)
    payload = json.dumps({"operation": "future_operation"})
    store.conn.execute(
        "UPDATE labeling_session_checkpoints SET payload_json = ? WHERE roi_idx = 1;",
        (payload,),
    )
    store.conn.commit()
    before = _saves(store)
    with pytest.raises(RebaseRefused, match="Row 1 .*'future_operation'"):
        rebase(
            store.path,
            "pose",
            actor="operator",
            reason="r",
            finish_apply=False,
            resave=True,
            backup_dir=tmp_path / "backups",
        )
    # Row 0 comes first and was not re-saved: no partial result.
    assert _saves(store) == before
    assert not (tmp_path / "backups").exists()
    assert store.list_events(task_id="pose", event_type=EVENT_TYPE) == []
