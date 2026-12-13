"""Several labelers sharing one recording's store through row-scoped tasks."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from fisheye.labeling import web
from fisheye.labeling.admin_inspect import inspect_tasks
from fisheye.labeling.assignment_store import SCHEMA_VERSION, LabelingStore
from fisheye.labeling.selection.task_split import split_rows_into_parts, split_task
from fisheye.labeling.task_assignee_sql import task_assignee_sql
from fisheye.labeling.task_import_rules import scope_overlap, task_import_refusals
from fisheye.utils import labeling_work
from tests.unit.fisheye.test_labeling_web_routes import _json_request, _running_server
from tests.unit.fisheye.test_mask_tail_apply_refresh import reviewed_archive  # noqa: F401
from tests.unit.fisheye.test_web_mask_tail_apply_integration import request


def _store(tmp_path) -> LabelingStore:
    store = LabelingStore(tmp_path / "labeling.sqlite")
    for user in ("ana", "ben", "cho"):
        store.upsert_labeling_user(user_id=user, status="active")
    return store


def _mask_task(task_id, rows, *, zarr="/data/rec_training.zarr", run="masks", **extra):
    scope = {"zarr_path": zarr, "refined_run": run}
    if rows is not None:
        scope["target_roi_indices"] = list(rows)
    return {
        "task_id": task_id,
        "recording_id": "rec",
        "workflow_kind": "subject_mask_component",
        "component_name": "subject_body",
        "run_name": run,
        "scope": scope,
        **extra,
    }


# --- who a task belongs to ----------------------------------------------------


def test_a_task_with_its_own_assignee_belongs_to_that_labeler_only(tmp_path):
    store = _store(tmp_path)
    try:
        store.upsert_task(**_mask_task("part-a", [0, 1]), task_assignee_user="ana")
        store.upsert_task(**_mask_task("part-b", [2, 3]), task_assignee_user="ben")
        # A recording assigned whole to one labeler still works as before.
        store.assign_recording(recording_id="solo", assignee_user="cho")
        store.upsert_task(
            recording_id="solo", task_id="solo-task", workflow_kind="keypoints"
        )

        assert [t["task_id"] for t in store.list_tasks_for_user("ana")] == ["part-a"]
        assert [t["task_id"] for t in store.list_tasks_for_user("ben")] == ["part-b"]
        assert [t["task_id"] for t in store.list_tasks_for_user("cho")] == ["solo-task"]
        task = store.get_task("part-a")
        assert task["assignee_user"] == "ana" and task["assignment_status"] == "active"
        assert task["task_assignee_user"] == "ana"
        solo = store.get_task("solo-task")
        assert solo["assignee_user"] == "cho" and solo["task_assignee_user"] is None
        assert [t["task_id"] for t in store.list_tasks(assignee_user="ben")] == [
            "part-b"
        ]

        session = store.create_session(task_id="part-a", user="ana")
        assert session.session_id
        with pytest.raises(PermissionError, match="not assigned to the current user"):
            store.create_session(task_id="part-a", user="ben")
        with pytest.raises(PermissionError, match="not assigned to the current user"):
            store.create_session(task_id="solo-task", user="ana")
        # The admin view names each task's own labeler.
        listed = {t["task_id"]: t for t in inspect_tasks(store.path)["tasks"]}
        assert (
            listed["part-a"]["assignee"] == "ana"
            and listed["part-b"]["assignee"] == "ben"
        )
    finally:
        store.close()


def test_a_recording_is_assigned_whole_or_shared_never_both(tmp_path):
    store = _store(tmp_path)
    try:
        store.upsert_task(**_mask_task("part-a", [0, 1]), task_assignee_user="ana")
        with pytest.raises(ValueError, match="shared through per-task assignees"):
            store.assign_recording(recording_id="rec", assignee_user="cho")
        with pytest.raises(ValueError, match="shared through per-task assignees"):
            store.assign_recording_with_session_closure(
                recording_id="rec", assignee_user="cho", assigned_by="admin"
            )
        assert store.get_assignment("rec") is None

        store.assign_recording(recording_id="solo", assignee_user="cho")
        solo = {**_mask_task("solo-part", [0]), "recording_id": "solo"}
        with pytest.raises(ValueError, match="assigned whole to cho"):
            store.upsert_task(**solo, task_assignee_user="ana")
        assert store.get_task("solo-part") is None

        # Finished shared work does not block assigning the recording later.
        store.upsert_task(**_mask_task("part-a", [0, 1]), state="complete")
        store.assign_recording(recording_id="rec", assignee_user="cho")
        assert store.get_task("part-a")["task_assignee_user"] == "ana"
    finally:
        store.close()


def test_reimport_keeps_the_assignee_and_a_change_waits_for_open_sessions(tmp_path):
    store = _store(tmp_path)
    try:
        store.upsert_task(**_mask_task("part-a", [0, 1]), task_assignee_user="ana")
        # No assignee argument: the task keeps the one it has.
        store.upsert_task(**_mask_task("part-a", [0, 1], title="Body masks"))
        assert store.get_task("part-a")["task_assignee_user"] == "ana"

        session = store.create_session(task_id="part-a", user="ana")
        with pytest.raises(RuntimeError, match="open session for ana"):
            store.upsert_task(**_mask_task("part-a", [0, 1]), task_assignee_user="ben")
        assert store.get_task("part-a")["assignee_user"] == "ana"
        store.close_session(session_id=session.session_id, user="ana")
        store.upsert_task(**_mask_task("part-a", [0, 1]), task_assignee_user="ben")
        assert store.get_task("part-a")["assignee_user"] == "ben"
        events = store.list_task_definition_events(task_id="part-a")
        assert events[0]["after"]["task_assignee_user"] == "ben"
        assert events[0]["before"]["task_assignee_user"] == "ana"

        # None clears it: the task then has no labeler until the recording gets one.
        store.upsert_task(**_mask_task("part-a", [0, 1]), task_assignee_user=None)
        assert store.get_task("part-a")["assignee_user"] is None
        assert store.list_tasks_for_user("ben") == []
    finally:
        store.close()


def test_a_store_from_before_the_column_gains_it_without_a_schema_bump(tmp_path):
    path = tmp_path / "labeling.sqlite"
    store = LabelingStore(path)
    store.upsert_labeling_user(user_id="cho", status="active")
    store.assign_recording(recording_id="solo", assignee_user="cho")
    store.upsert_task(
        recording_id="solo", task_id="old-task", workflow_kind="keypoints"
    )
    store.close()
    # Put the file back into the shape older code wrote.
    conn = sqlite3.connect(path)
    conn.execute("DROP INDEX idx_labeling_tasks_task_assignee;")
    conn.execute("ALTER TABLE labeling_tasks DROP COLUMN task_assignee_user;")
    conn.commit()
    assert "task_assignee_user" not in {
        r[1] for r in conn.execute("PRAGMA table_info(labeling_tasks);")
    }
    # A read-only reader on that old file still finds each task's labeler.
    assert task_assignee_sql(conn) == "a.assignee_user"
    conn.close()
    assert inspect_tasks(path)["tasks"][0]["assignee"] == "cho"

    store = LabelingStore(path)
    try:
        task = store.get_task("old-task")
        assert task["assignee_user"] == "cho" and task["task_assignee_user"] is None
        assert [t["task_id"] for t in store.list_tasks_for_user("cho")] == ["old-task"]
        version = store.conn.execute(
            "SELECT value FROM labeling_schema_meta WHERE key = 'schema_version';"
        ).fetchone()[0]
        # Additive: older servers keep sharing the store.
        assert int(version) == SCHEMA_VERSION == 9
        assert (
            task_assignee_sql(store.conn)
            == "COALESCE(t.task_assignee_user, a.assignee_user)"
        )
    finally:
        store.close()


# --- overlap ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "reason"),
    [
        (
            _mask_task("a", [0, 1, 2]),
            _mask_task("b", [2, 3]),
            "same target_roi_indices",
        ),
        (_mask_task("a", [0, 1]), _mask_task("b", None), "covers every row"),
        (_mask_task("a", None), _mask_task("b", None), "covers every row"),
        # A task that names no run can meet any run on the store.
        (_mask_task("a", [0]), _mask_task("b", [0], run=""), "same target_roi_indices"),
    ],
)
def test_tasks_that_share_rows_overlap(first, second, reason):
    found = scope_overlap(first, second)
    assert found is not None and reason in found["reason"]
    assert scope_overlap(second, first) is not None


def test_tasks_on_different_rows_runs_components_or_stores_do_not_overlap():
    base = _mask_task("a", [0, 1])
    assert scope_overlap(base, _mask_task("b", [2, 3])) is None
    assert scope_overlap(base, _mask_task("b", [0, 1], run="other_run")) is None
    assert scope_overlap(base, _mask_task("b", [0, 1], zarr="/data/other.zarr")) is None
    assert (
        scope_overlap(base, {**_mask_task("b", [0, 1]), "component_name": "eye_left"})
        is None
    )
    # Box tasks are outside this rule.
    box = {
        "task_id": "c",
        "workflow_kind": "detect_training",
        "scope": {"zarr_path": "/d.zarr"},
    }
    assert scope_overlap(box, dict(box, task_id="d")) is None


def test_keypoint_tasks_compare_like_with_like():
    def keypoints(task_id, **scope):
        return {
            "task_id": task_id,
            "workflow_kind": "keypoints",
            "scope": {
                "zarr_path": "/data/rec_training.zarr",
                "refined_run": "kp",
                **scope,
            },
        }

    assert (
        scope_overlap(
            keypoints("a", target_frames=[5, 6]), keypoints("b", target_frames=[7])
        )
        is None
    )
    assert (
        scope_overlap(
            keypoints("a", target_frames=[5, 6]), keypoints("b", target_frames=[6])
        )
        is not None
    )
    mixed = scope_overlap(
        keypoints("a", target_frames=[5]), keypoints("b", target_roi_indices=[9])
    )
    assert mixed is not None and "cannot be compared" in mixed["reason"]


def test_import_refuses_the_whole_manifest_and_imports_nothing(tmp_path, capsys):
    store = _store(tmp_path)
    store.upsert_task(**_mask_task("existing", [4, 5]), task_assignee_user="ana")
    store.upsert_task(**_mask_task("finished", [0, 1]), state="complete")
    store.assign_recording(recording_id="solo", assignee_user="cho")
    store.close()
    manifest = tmp_path / "tasks.json"

    def run(tasks, *flags):
        manifest.write_text(json.dumps({"tasks": tasks}))
        code = labeling_work.main(
            [
                "--store",
                str(tmp_path / "labeling.sqlite"),
                "import-tasks",
                "--input",
                str(manifest),
                *flags,
            ]
        )
        return code, json.loads(capsys.readouterr().out)

    # One good task and one that shares row 5 with a task already in the store.
    code, out = run(
        [
            _mask_task("new-ok", [6, 7], assignee_user="ben"),
            _mask_task("new-bad", [5, 8], assignee_user="ben"),
        ],
        "--apply",
    )
    assert code == 2 and out["ok"] is False and out["applied"] is False
    refusal = out["refusals"][0]
    assert refusal["code"] == "task_scope_overlap"
    assert (refusal["task_id"], refusal["other_task_id"]) == ("new-bad", "existing")
    assert refusal["other_task_is_in"] == "the store" and refusal[
        "shared_rows_first"
    ] == [5]

    # Two tasks in the same manifest that share a row.
    code, out = run([_mask_task("x", [10, 11]), _mask_task("y", [11])], "--apply")
    assert code == 2 and out["refusals"][0]["other_task_is_in"] == "this manifest"

    # An unknown labeler, and a per-task assignee on a recording assigned whole.
    code, out = run([_mask_task("z", [20], assignee_user="nobody")], "--apply")
    assert (
        code == 2 and out["refusals"][0]["code"] == "inactive_or_unknown_assignee_user"
    )
    solo = {
        **_mask_task("s", [0], zarr="/data/solo.zarr", assignee_user="ana"),
        "recording_id": "solo",
    }
    code, out = run([solo], "--apply")
    assert (
        code == 2
        and out["refusals"][0]["code"] == "task_assignee_on_assigned_recording"
    )

    check = LabelingStore(tmp_path / "labeling.sqlite")
    try:
        assert {t["task_id"] for t in check.list_tasks()} == {"existing", "finished"}
        # Rows of a finished task are free again, and a clean manifest imports.
        assert (
            task_import_refusals(
                check, [_mask_task("redo", [0, 1], assignee_user="ben")]
            )
            == []
        )
    finally:
        check.close()
    code, out = run(
        [
            _mask_task("new-a", [0, 1], assignee_user="ben"),
            _mask_task("new-b", [6, 7], assignee_user="cho"),
        ],
        "--apply",
    )
    assert code == 0 and out["applied_count"] == 2
    # A task with its own labeler needs no recording assignment, so the
    # "recording has no assignment" warning must not appear.
    assert "task_recording_missing_assignment" not in out["warning_codes"]
    # Re-importing the same manifest is not an overlap with itself.
    code, out = run(
        [
            _mask_task("new-a", [0, 1], assignee_user="ben"),
            _mask_task("new-b", [6, 7], assignee_user="cho"),
        ],
        "--apply",
    )
    assert code == 0
    check = LabelingStore(tmp_path / "labeling.sqlite")
    try:
        assert check.get_task("new-a")["assignee_user"] == "ben"
        assert check.get_task("new-b")["assignee_user"] == "cho"
    finally:
        check.close()


# --- splitting a selection ------------------------------------------------------


def _selection_rows():
    rows = []
    for bout_id, start, length in ((7, 100, 9), (8, 300, 11)):
        rows += [
            {
                "reason": "full_swim_bout",
                "swim_bout": {"bout_id": bout_id, "phase": "whole_bout"},
            }
            for _ in range(length)
        ]
    rows += [
        {"reason": "swim_bout", "swim_bout": {"bout_id": 50 + i, "phase": "peak"}}
        for i in range(20)
    ]
    rows += [
        {"reason": "low_foreground_confidence", "swim_bout": None} for _ in range(10)
    ]
    rows += [{"reason": "mask_area_outlier", "swim_bout": None} for _ in range(8)]
    rows += [{"reason": "temporal_coverage", "swim_bout": None} for _ in range(2)]
    return rows


@pytest.mark.parametrize("parts", [1, 2, 3, 4])
def test_split_covers_every_row_once_and_keeps_whole_bouts_together(parts):
    rows = _selection_rows()
    groups = split_rows_into_parts(rows, parts)
    assert len(groups) == parts
    assert sorted(p for g in groups for p in g) == list(range(len(rows)))
    for bout_id in (7, 8):
        holders = [
            index
            for index, group in enumerate(groups)
            if any(
                rows[p]["reason"] == "full_swim_bout"
                and rows[p]["swim_bout"]["bout_id"] == bout_id
                for p in group
            )
        ]
        assert len(holders) == 1
    sizes = [len(g) for g in groups]
    assert max(sizes) - min(sizes) <= 1
    if parts > 1:
        # Each reason is dealt across the parts, not piled onto one labeler.
        for reason in ("swim_bout", "low_foreground_confidence", "mask_area_outlier"):
            counts = [sum(rows[p]["reason"] == reason for p in g) for g in groups]
            assert min(counts) >= 1
    assert split_rows_into_parts(rows, parts) == groups


def test_split_refuses_impossible_counts_and_builds_importable_tasks(tmp_path):
    rows = _selection_rows()
    with pytest.raises(ValueError, match="positive integer"):
        split_rows_into_parts(rows, 0)
    with pytest.raises(ValueError, match="whole bout counts as one unit"):
        split_rows_into_parts(rows[:9], 2)  # nine frames of one bout: one unit

    groups = [[10, 11, 12], [20, 21]]
    tasks = split_task(
        _mask_task("batch", None, title="Body masks"), groups, assignees=["ana", "ben"]
    )
    assert [t["task_id"] for t in tasks] == ["batch-part1of2", "batch-part2of2"]
    assert [t["scope"]["target_roi_indices"] for t in tasks] == groups
    assert [t["assignee_user"] for t in tasks] == ["ana", "ben"]
    assert tasks[0]["title"] == "Body masks · part 1/2"
    with pytest.raises(ValueError, match="share no row"):
        split_task(_mask_task("batch", None), [[1, 2], [2, 3]])
    with pytest.raises(ValueError, match="2 tasks need 2 assignees"):
        split_task(_mask_task("batch", None), groups, assignees=["ana"])
    store = _store(tmp_path)
    try:
        assert task_import_refusals(store, tasks) == []
    finally:
        store.close()


# --- each labeler finds their own tasks in the queue --------------------------


def _queue_tasks(payload, key):
    return {
        task["task_id"]: task
        for dataset in payload[key]
        for recording in dataset["recordings"]
        for task in recording["tasks"]
    }


def test_each_labeler_sees_only_their_own_tasks_in_the_queue(tmp_path):
    """A recording shared by per-task assignees has no recording assignment.

    The queue used to list only recordings with one, so labelers who had been
    emailed found an empty page.
    """

    store = _store(tmp_path)
    labelers = ("ana", "ben", "cho")
    try:
        for index, user in enumerate(labelers):
            rows = [2 * index, 2 * index + 1]
            store.upsert_task(
                **_mask_task(f"body-{user}", rows), task_assignee_user=user
            )
            store.upsert_task(
                **{
                    **_mask_task(f"eye-{user}", rows),
                    "component_name": "eye_left",
                },
                task_assignee_user=user,
            )
        assert store.list_assignments() == []
        # A recording assigned whole keeps working, and so does one whose
        # assignment is no longer active: its tasks stay hidden.
        store.upsert_labeling_user(user_id="dee", status="active")
        store.assign_recording(recording_id="solo", assignee_user="dee")
        store.upsert_task(
            recording_id="solo", task_id="solo-task", workflow_kind="keypoints"
        )
        store.assign_recording(recording_id="paused", assignee_user="dee")
        store.upsert_task(
            recording_id="paused", task_id="paused-task", workflow_kind="keypoints"
        )
        store.assign_recording(
            recording_id="paused", assignee_user="dee", status="paused"
        )

        for user in labelers:
            own = {f"body-{user}", f"eye-{user}"}
            summary = store.task_summary_for_user(user)
            assert summary["recording_count"] == 1
            (recording,) = summary["recordings"]
            assert recording["recording_id"] == "rec"
            assert recording["assignee_user"] == user
            assert {t["task_id"] for t in recording["tasks"]} == own
            assert recording["total_task_count"] == 2
            assert recording["startable_task_count"] == 2

            with _running_server(store, user=user) as base:
                status, lean = _json_request(
                    base, f"/api/me/queue?expected_user={user}"
                )
                full_status, full = _json_request(
                    base, f"/api/me/datasets?expected_user={user}"
                )
                assert status == full_status == 200
                lean_tasks = _queue_tasks(lean, "datasets")
                assert set(lean_tasks) == own
                assert set(_queue_tasks(full, "dataset_queue")) == own
                assert lean["progress"]["open_task_count"] == 2
                assert full["dataset_queue_state"]["code"] != "no_open_dataset_work"
                assert full["empty_state"]["code"] == "has_open_work"
                for task_id in sorted(own):
                    start = lean_tasks[task_id]["start"]
                    assert start["ready"] is True
                    assert start["endpoint"] == f"/api/tasks/{task_id}/open"
                # The Start button opens their own task and refuses another's.
                opened_status, opened = _json_request(
                    base,
                    f"/api/tasks/body-{user}/open",
                    method="POST",
                    payload={},
                )
                assert opened_status == 200 and opened["ok"] is True
                other = next(name for name in labelers if name != user)
                refused_status, _ = _json_request(
                    base,
                    f"/api/tasks/body-{other}/open",
                    method="POST",
                    payload={},
                )
                assert refused_status == 403, refused_status

        solo = store.task_summary_for_user("dee")
        assert [r["recording_id"] for r in solo["recordings"]] == ["solo"]
        assert [t["task_id"] for t in solo["recordings"][0]["tasks"]] == ["solo-task"]
    finally:
        store.close()


def test_restoring_a_backup_is_blocked_while_per_task_labelers_have_open_tasks(tmp_path):
    from fisheye.labeling.web_zarr_backup import _restore_assignment_conflicts_impl

    store = _store(tmp_path)
    try:
        store.upsert_task(**_mask_task("part-a", [0, 1]), task_assignee_user="ana")
        store.upsert_task(**_mask_task("part-b", [2, 3]), task_assignee_user="ben")
        assert store.get_assignment("rec") is None
        (conflict,) = _restore_assignment_conflicts_impl(store, ["rec", "unknown-rec"])
        assert conflict["recording_id"] == "rec"
        assert conflict["assignee_user"] == "ana, ben"
        assert "one task at a time" in conflict["details"]
        # Finished work no longer blocks a restore.
        for task_id in ("part-a", "part-b"):
            store.update_task_state(task_id=task_id, state="complete")
        assert _restore_assignment_conflicts_impl(store, ["rec"]) == []
    finally:
        store.close()


# --- two labelers, one mask run, the real save and Apply path -------------------


def test_two_labelers_save_and_apply_different_rows_of_one_mask_run(
    reviewed_archive,  # noqa: F811 (the imported fixture)
    tmp_path,
):
    path, root, initial = reviewed_archive
    mask_path = initial["paths"]["mask_edit"]
    mask_name = mask_path.split("/")[1]
    masks = root[mask_path]["masks_roi"]
    assert masks.shape[0] == 2

    store = _store(tmp_path)
    try:
        base_task = {
            "task_id": "cam-body",
            "recording_id": "rec",
            "workflow_kind": "subject_mask_component",
            "component_name": "subject_body",
            "run_name": mask_name,
            "scope": {"zarr_path": str(path), "refined_run": mask_name},
        }
        tasks = split_task(base_task, [[0], [1]], assignees=["ana", "ben"])
        assert task_import_refusals(store, tasks) == []
        for task in tasks:
            assignee = task.pop("assignee_user")
            store.upsert_task(**task, task_assignee_user=assignee)

        edits = {}
        for row, user in ((0, "ana"), (1, "ben")):
            edited = np.asarray(masks[row, 0]).copy()
            edited[2 + row : 6 + row, 2:8] = 1
            edits[user] = edited
        sessions = {
            "ana": store.create_session(task_id="cam-body-part1of2", user="ana"),
            "ben": store.create_session(task_id="cam-body-part2of2", user="ben"),
        }
        routes = {
            u: f"/api/sessions/{s.session_id}/subject-mask" for u, s in sessions.items()
        }

        def save(user):
            with _running_server(store, user=user) as base:
                status, nav = request(base, routes[user] + "/nav", {"position": 0})
                assert status == 200, nav
                status, out = request(
                    base,
                    routes[user] + "/save",
                    {
                        "mask": web._raw_array_payload(edits[user]),
                        "target_token": nav["state"]["target_token"],
                    },
                )
                assert status == 200, out
                return out

        def apply(user, apply_id):
            with _running_server(store, user=user) as base:
                status, nav = request(base, routes[user] + "/nav", {"position": 0})
                assert status == 200, nav
                return request(
                    base,
                    routes[user] + "/apply",
                    {
                        "apply_id": apply_id,
                        "target_token": nav["state"]["target_token"],
                    },
                )

        # Both labelers save before either applies, so the second Apply is made
        # against a run whose edit_revision the first Apply has already moved.
        save("ana")
        save("ben")
        revision_before = int(root[mask_path].attrs.get("edit_revision", 0))
        status, out = apply("ben", "apply-ben")
        assert status == 200, out
        assert out["result"]["stale_checkpoint_count"] == 0
        assert int(root[mask_path].attrs["edit_revision"]) == revision_before + 1
        np.testing.assert_array_equal(np.asarray(masks[1, 0]), edits["ben"])
        assert not np.array_equal(np.asarray(masks[0, 0]), edits["ana"])

        status, out = apply("ana", "apply-ana")
        assert status == 200, out
        # Ana's save was made at the older revision, on a row Ben never touched.
        assert out["result"]["stale_checkpoint_count"] == 0
        np.testing.assert_array_equal(np.asarray(masks[0, 0]), edits["ana"])
        np.testing.assert_array_equal(np.asarray(masks[1, 0]), edits["ben"])
        assert int(root[mask_path].attrs["edit_revision"]) == revision_before + 2

        # Each labeler reaches only their own row, and only their own task.
        with _running_server(store, user="ana") as base:
            status, nav = request(base, routes["ana"] + "/nav", {"position": 1})
            assert status != 200 or nav["state"]["position"] == 0
            status, _ = request(base, routes["ben"] + "/nav", {"position": 0})
            assert status in (401, 403, 404)
    finally:
        store.close()


# --- telling labelers about per-task work ---------------------------------------


def test_import_notifies_each_task_assignee_through_the_assignment_email(
    tmp_path, capsys, monkeypatch
):
    from email import message_from_bytes

    from fisheye.labeling.notifications import send_assignment_available_notification

    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.upsert_labeling_user(
        user_id="ana", status="active", email="ana@example.org", display_name="Ana"
    )
    store.upsert_labeling_user(
        user_id="ben", status="active", email="ben@example.org", display_name="Ben"
    )
    store.upsert_labeling_user(user_id="cho", status="active")  # no email on file
    store.assign_recording(recording_id="whole", assignee_user="cho")
    store.close()
    tasks = [
        _mask_task("ana-body", [0, 1], assignee_user="ana"),
        {
            **_mask_task("ana-eye", [0, 1], assignee_user="ana"),
            "component_name": "eye_left",
        },
        _mask_task("ben-body", [2, 3], assignee_user="ben"),
        _mask_task("cho-body", [4, 5], assignee_user="cho"),
        # No per-task assignee: this task reaches its labeler through the
        # recording assignment, which has its own notification.
        {**_mask_task("w", [0], zarr="/data/whole.zarr"), "recording_id": "whole"},
    ]
    manifest = tmp_path / "tasks.json"
    manifest.write_text(json.dumps({"tasks": tasks}))
    outbox = tmp_path / "outbox"

    def run(*flags):
        code = labeling_work.main(
            [
                "--store",
                str(tmp_path / "labeling.sqlite"),
                "import-tasks",
                "--input",
                str(manifest),
                "--actor",
                "admin",
                "--notify",
                "--notification-mode",
                "outbox",
                "--notification-base-url",
                "http://labeling.example",
                *flags,
            ]
        )
        return code, json.loads(capsys.readouterr().out)

    monkeypatch.setenv("PALETTE_LABELING_NOTIFICATION_OUTBOX", str(outbox))
    # A dry run says who would be told and sends nothing.
    code, out = run()
    assert code == 0 and out["dry_run"] is True and "notifications" not in out
    assert [(g["assignee_user"], g["task_ids"]) for g in out["would_notify"]] == [
        ("ana", ["ana-body", "ana-eye"]),
        ("ben", ["ben-body"]),
        ("cho", ["cho-body"]),
    ]
    assert not outbox.exists()

    code, out = run("--apply")
    assert code == 0 and out["applied_count"] == 5
    sent = {n["to_user"]: n for n in out["notifications"]}
    # One message per labeler and recording, however many tasks are theirs.
    assert sorted(sent) == ["ana", "ben", "cho"]
    assert sent["ana"]["status"] == "queued" and sent["ana"]["task_ids"] == [
        "ana-body",
        "ana-eye",
    ]
    assert sent["ben"]["status"] == "queued"
    assert sent["cho"]["status"] == "skipped"
    assert sent["cho"]["reason"] == "missing_recipient_email"

    messages = {
        str(m["To"]): m
        for m in (message_from_bytes(p.read_bytes()) for p in outbox.glob("*.eml"))
    }
    assert sorted(messages) == ["ana@example.org", "ben@example.org"]
    store = LabelingStore(tmp_path / "labeling.sqlite")
    try:
        # It is the recording-assignment email itself, not a new message.
        reference = send_assignment_available_notification(
            user=store.get_labeling_user("ana"),
            assignment={
                "recording_id": "rec",
                "assignee_user": "ana",
                "status": "active",
                "notes": "2 labeling tasks on this recording are assigned to you.",
            },
            actor_user="admin",
            config=web._notification_config_from_values(
                mode="outbox", base_url="http://labeling.example"
            ),
        )
        ours = messages["ana@example.org"]
        theirs = message_from_bytes(
            open(str(reference["outbox_eml_path"]), "rb").read()
        )
        assert ours["Subject"] == theirs["Subject"]
        assert ours["Subject"] == "Palette dataset available for labeling: rec"
        assert ours.get_payload() == theirs.get_payload()
        assert "Your labeling queue: http://labeling.example" in ours.get_payload()
        assert ours["X-Palette-Labeling-Notification-Kind"] == "assignment_available"

        events = [
            e
            for e in store.list_assignment_events(recording_id="rec")
            if str(e["event_type"]).startswith("assignment_notification")
        ]
        assert sorted((e["event_type"], e["after"]["to_user"]) for e in events) == [
            ("assignment_notification_queued", "ana"),
            ("assignment_notification_queued", "ben"),
            ("assignment_notification_skipped", "cho"),
        ]
        assert all(e["actor_user"] == "admin" for e in events)
    finally:
        store.close()
