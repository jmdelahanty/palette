"""The mask editor's absent mark, through the editor's own save and Apply routes.

A seeded editable run with one row whose ``eye_left`` seed is empty: the row is
unsupervised until a labeler draws it or marks the eye absent.
"""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.labeling import absent_mark_check, label_history, web, web_mask_absent
from fisheye.labeling.admin_apply_on_behalf import apply_on_behalf
from fisheye.labeling.assignment_store import LabelingStore
from fisheye.labeling.rebase_stale_mask_saves import rebase_plan, rebase_stale_saves
from fisheye.labeling.task_completion import check_task_completion_ready
from tests.unit.fisheye.test_labeling_web_routes import _running_server
from tests.unit.fisheye.test_mask_tasks_recording_name_and_empty_seed import (  # noqa: F401  (fixtures)
    EDITABLE,
    _node_scratch_outside_tmp,
    _plan,
    _seeded_store,
    no_registry,
)
from tests.unit.fisheye.test_peer_review import _store_digest, _tree_digest
from tests.unit.fisheye.test_web_mask_tail_apply_integration import request

EMPTY_ROW = 1  # the seed left eye_left empty on this row
USER = "labeler-a"


def _run(path):
    return zarr.open_group(str(path), mode="r", use_consolidated=False)[f"refined_subject_masks_runs/{EDITABLE}"]


def _cell(path, name: str, component: str, row: int = EMPTY_ROW) -> bool:
    run = _run(path)
    if name not in run:
        return False
    return bool(run[name][row, list(run.attrs["mask_labels"]).index(component)])


class Editor:
    """One labeler session on one task, driven through the HTTP routes."""

    def __init__(self, base: str, store: LabelingStore, task_id: str):
        self.base, self.store = base, store
        self.session = store.create_session(task_id=task_id, user=USER)
        self.route = f"/api/sessions/{self.session.session_id}/subject-mask"

    def current(self, roi: int | None = None):
        if roi is not None:
            status, out = request(self.base, self.route + "/nav", {"roi_idx": roi})
            assert status == 200, out
        status, out = request(self.base, self.route + "/roi/current")
        assert status == 200, out
        return out

    def save(self, roi: int, mask: np.ndarray, **body):
        token = self.current(roi)["state"]["target_token"]
        return request(
            self.base, self.route + "/save",
            {"mask": web._raw_array_payload(mask), "target_token": token, "advance": False, **body},
        )

    def apply(self, apply_id: str):
        token = self.current()["state"]["target_token"]
        return request(self.base, self.route + "/apply", {"apply_id": apply_id, "target_token": token})


@pytest.fixture
def seeded_store(tmp_path, monkeypatch, no_registry):
    """The seeded Zarr, a labeling store and the three tasks, with no server running."""

    path = _seeded_store(tmp_path, monkeypatch, one_eye_rows=(EMPTY_ROW,))
    store = LabelingStore(tmp_path / "labeling.sqlite")
    store.upsert_labeling_user(user_id=USER, status="active")
    tasks: dict[str, str] = {}
    for component, extra in (("eye_left", ["--split-empty-seed"]), ("subject_body", [])):
        for task in _plan(path, tmp_path, component, extra)[1]:
            store.assign_recording(recording_id=task["recording_id"], assignee_user=USER, assigned_by=USER)
            store.upsert_task(
                recording_id=task["recording_id"], task_id=task["task_id"], workflow_kind=task["workflow_kind"],
                run_name=task["run_name"], component_name=task["component_name"], scope=task["scope"],
                zarr_use=task.get("zarr_use"), stage_group=task.get("stage_group"),
            )
            kind = "missing" if task["task_id"].endswith("-missing") else (
                "seeded" if task["task_id"].endswith("-seeded") else component)
            tasks[kind] = task["task_id"]
    shape = tuple(int(v) for v in _run(path)["masks_roi"].shape[2:])
    try:
        yield path, store, tasks, shape
    finally:
        store.close()


@pytest.fixture
def seeded(seeded_store):
    path, store, tasks, shape = seeded_store
    with _running_server(store, user=USER) as base:
        yield path, store, tasks, base, shape


def _drawn(shape):
    mask = np.zeros(shape, np.uint8)
    mask[2:5, 2:5] = 1
    return mask


def test_a_mark_is_saved_applied_recorded_and_lifts_the_completion_refusal(seeded):
    path, store, tasks, base, shape = seeded
    editor = Editor(base, store, tasks["missing"])
    empty = np.zeros(shape, np.uint8)

    before = editor.current(EMPTY_ROW)
    assert before["absent_mark"] == {"markable": True, "applied": False, "saved": None, "marked": False}
    guard = before["state"]["component_review_completion_guard"]
    assert guard["ready"] is False and guard["not_ready_reason"] == web_mask_absent.NOT_READY_REASON
    assert guard["unlabelled_rows"] == [EMPTY_ROW] and guard["unlabelled_row_count"] == 1
    refusal = check_task_completion_ready(store, store.get_task(tasks["missing"]))
    assert refusal.ready is False and refusal.error == web_mask_absent.NOT_READY_REASON
    assert f"ROI {EMPTY_ROW}" in refusal.details and "mark it absent" in refusal.details
    # The browser's Complete button gets the same refusal and sentence.
    status, out = request(base, f"/api/sessions/{editor.session.session_id}/complete", {})
    assert status == 409 and out["error"] == web_mask_absent.NOT_READY_REASON, out
    assert "mark it absent" in json.dumps(out) and store.get_task(tasks["missing"])["state"] == "pending"

    status, out = editor.save(EMPTY_ROW, empty, marked_absent=True)
    assert status == 200, out
    saved = editor.current(EMPTY_ROW)
    assert saved["absent_mark"] == {"markable": True, "applied": False, "saved": True, "marked": True}
    assert _cell(path, "marked_absent", "eye_left") is False  # nothing reaches the Zarr before Apply

    status, out = editor.apply("mark-1")
    assert status == 200, out
    assert out["result"]["applied_checkpoint_count"] == 1
    assert _cell(path, "marked_absent", "eye_left") is True
    # The empty mask equals the empty seed, so the mark is the only thing that says "reviewed".
    assert _cell(path, "edit_applied", "eye_left") is False and _cell(path, "seed_valid", "eye_left") is False
    column = list(_run(path).attrs["mask_labels"]).index("eye_left")
    assert not np.asarray(_run(path)["masks_roi"][EMPTY_ROW, column]).any()

    after = editor.current(EMPTY_ROW)
    assert after["absent_mark"] == {"markable": True, "applied": True, "saved": None, "marked": True}
    guard = after["state"]["component_review_completion_guard"]
    assert guard["not_ready_reason"] == "component_review_pending" and "unlabelled_rows" not in guard

    # The Apply receipt keeps the mark with the payload.
    receipts = sqlite3.connect(f"file:{store.path}?mode=ro", uri=True).execute(
        "SELECT checkpoints_json FROM labeling_checkpoint_apply_receipts WHERE apply_id = 'mark-1';"
    ).fetchall()
    (entry,) = json.loads(receipts[0][0])
    assert entry["roi_idx"] == EMPTY_ROW and entry["payload"][web_mask_absent.PAYLOAD_KEY] is True


def test_every_applied_save_sets_the_cell_so_drawing_or_a_plain_save_clears_the_mark(seeded):
    path, store, tasks, base, shape = seeded
    editor = Editor(base, store, tasks["missing"])
    empty = np.zeros(shape, np.uint8)
    assert editor.save(EMPTY_ROW, empty, marked_absent=True)[0] == 200
    assert editor.apply("mark-1")[0] == 200 and _cell(path, "marked_absent", "eye_left") is True

    # An empty save without the flag removes the mark: the row is unlabelled again.
    assert editor.save(EMPTY_ROW, empty)[0] == 200
    pending = editor.current(EMPTY_ROW)["absent_mark"]
    assert pending == {"markable": True, "applied": True, "saved": False, "marked": False}
    assert editor.apply("unmark")[0] == 200
    assert _cell(path, "marked_absent", "eye_left") is False
    guard = editor.current(EMPTY_ROW)["state"]["component_review_completion_guard"]
    assert guard["not_ready_reason"] == web_mask_absent.NOT_READY_REASON

    # Mark again, then draw: the drawing is an applied edit and the mark is gone.
    assert editor.save(EMPTY_ROW, empty, marked_absent=True)[0] == 200 and editor.apply("mark-2")[0] == 200
    assert editor.save(EMPTY_ROW, _drawn(shape))[0] == 200 and editor.apply("draw")[0] == 200
    assert _cell(path, "marked_absent", "eye_left") is False and _cell(path, "edit_applied", "eye_left") is True
    guard = editor.current(EMPTY_ROW)["state"]["component_review_completion_guard"]
    assert guard["not_ready_reason"] == "component_review_pending"


def test_a_mark_is_refused_with_pixels_on_the_body_or_when_malformed(seeded):
    path, store, tasks, base, shape = seeded
    archive_before = _tree_digest(path)
    eye = Editor(base, store, tasks["missing"])
    status, out = eye.save(EMPTY_ROW, _drawn(shape), marked_absent=True)
    assert status == 400 and "only when its mask is empty" in json.dumps(out)
    status, out = eye.save(EMPTY_ROW, np.zeros(shape, np.uint8), marked_absent="yes")
    assert status == 400 and "true or false" in json.dumps(out)

    body = Editor(base, store, tasks["subject_body"])
    assert body.current(0)["absent_mark"]["markable"] is False
    status, out = body.save(0, np.zeros(shape, np.uint8), marked_absent=True)
    assert status == 400 and "cannot be marked absent" in json.dumps(out)

    assert store.count_unapplied_session_checkpoints(task_id=tasks["missing"]) == 0
    assert store.count_unapplied_session_checkpoints(task_id=tasks["subject_body"]) == 0
    assert _tree_digest(path) == archive_before


def test_apply_refuses_a_mark_with_pixels_before_writing(seeded):
    path, store, tasks, base, shape = seeded
    # Apply's own check, on a payload no save route produces: pixels together with the mark.
    runtime = SimpleNamespace(component_name="eye_left")
    marked = {"payload": {web_mask_absent.PAYLOAD_KEY: True}}
    with pytest.raises(ValueError, match="only when its mask is empty"):
        web_mask_absent.apply_row_flag(runtime, marked, roi_idx=EMPTY_ROW, edited_mask=_drawn(shape))
    with pytest.raises(ValueError, match="cannot be marked absent"):
        web_mask_absent.apply_row_flag(
            SimpleNamespace(component_name="subject_body"), marked, roi_idx=0, edited_mask=np.zeros(shape, np.uint8))
    with pytest.raises(ValueError, match="true or false"):
        web_mask_absent.checkpoint_flag({"payload": {web_mask_absent.PAYLOAD_KEY: 1}})
    assert web_mask_absent.apply_row_flag(runtime, marked, roi_idx=EMPTY_ROW, edited_mask=np.zeros(shape, np.uint8))
    assert web_mask_absent.writer_flags([False, False]) is None
    assert web_mask_absent.writer_flags([False, True]) == [False, True]

    # A saved row changed behind the store's back is refused by its snapshot digest; nothing is written.
    editor = Editor(base, store, tasks["missing"])
    assert editor.save(EMPTY_ROW, _drawn(shape))[0] == 200
    token = editor.current()["state"]["target_token"]
    row = store.conn.execute(
        "SELECT checkpoint_id, payload_json FROM labeling_session_checkpoints WHERE task_id = ?;",
        (tasks["missing"],),
    ).fetchone()
    payload = json.loads(row[1])
    payload[web_mask_absent.PAYLOAD_KEY] = True
    store.conn.execute(
        "UPDATE labeling_session_checkpoints SET payload_json = ? WHERE checkpoint_id = ?;",
        (json.dumps(payload), row[0]),
    )
    store.conn.commit()
    archive_before = _tree_digest(path)
    status, out = request(base, editor.route + "/apply", {"apply_id": "bad-mark", "target_token": token})
    assert status != 200, out
    assert _tree_digest(path) == archive_before and _cell(path, "marked_absent", "eye_left") is False


def test_rows_with_a_seed_and_runs_without_seed_validity_are_never_blocked(seeded):
    path, store, tasks, base, shape = seeded
    seeded_rows = Editor(base, store, tasks["seeded"])
    row = int(seeded_rows.current()["roi_idx"])
    guard = seeded_rows.current()["state"]["component_review_completion_guard"]
    assert row != EMPTY_ROW and guard["not_ready_reason"] == "component_review_pending"
    # The body cannot be marked, so the check never applies to it.
    body = Editor(base, store, tasks["subject_body"])
    assert body.current()["state"]["component_review_completion_guard"]["not_ready_reason"] == "component_review_pending"


def test_the_check_compares_receipts_with_the_zarr_and_lists_unapplied_marks(seeded, capsys):
    path, store, tasks, base, shape = seeded
    editor = Editor(base, store, tasks["missing"])
    empty = np.zeros(shape, np.uint8)
    assert editor.save(EMPTY_ROW, empty, marked_absent=True)[0] == 200

    # Saved, not applied: nothing to compare yet, and the save is listed for the rollback rule.
    report = absent_mark_check.check_absent_marks(store.path)
    assert report["summary"]["rows_with_an_applied_save"] == 0
    assert [(s["task_id"], s["roi_idx"], s["state"]) for s in report["unapplied_marked_saves"]] == [
        (tasks["missing"], EMPTY_ROW, "active")]

    assert editor.apply("mark-1")[0] == 200
    archive_before, store_before = _tree_digest(path), _store_digest(store.path)
    report = absent_mark_check.check_absent_marks(store.path, task_id=tasks["missing"])
    assert (_tree_digest(path), _store_digest(store.path)) == (archive_before, store_before)
    assert report["summary"] == {
        "rows_with_an_applied_save": 1, "marks_in_receipt_and_zarr": 1, "receipt_marked_zarr_not": 0,
        "zarr_marked_receipt_not": 0, "unapplied_marked_saves": 0, "unreadable_runs": 0,
    }
    assert absent_mark_check.main(["--store", str(store.path), "--zarr", str(path)]) == 0
    capsys.readouterr()

    # The history tool shows which applied version carried the mark.
    history = label_history.label_history(store.path, task_id=tasks["missing"])
    (row,) = history["rows"]
    assert [v.get("marked_absent") for v in row["versions"]] == [True]

    # What a server older than the mark leaves: the receipt says marked, the Zarr cell is False.
    run = zarr.open_group(str(path), mode="r+", use_consolidated=False)[f"refined_subject_masks_runs/{EDITABLE}"]
    cells = np.asarray(run["marked_absent"][:])
    cells[:] = False
    run["marked_absent"][:] = cells
    report = absent_mark_check.check_absent_marks(store.path)
    assert [(r["component_name"], r["roi_idx"], r["latest_apply_id"]) for r in report["receipt_marked_zarr_not"]] == [
        ("eye_left", EMPTY_ROW, "mark-1")]
    assert absent_mark_check.main(["--store", str(store.path), "--format", "json"]) == 1
    assert json.loads(capsys.readouterr().out)["summary"]["receipt_marked_zarr_not"] == 1

    # A drawn row whose Zarr cell says marked is the other mismatch.
    assert editor.save(EMPTY_ROW, _drawn(shape))[0] == 200 and editor.apply("draw")[0] == 200
    cells[EMPTY_ROW, list(run.attrs["mask_labels"]).index("eye_left")] = True
    run["marked_absent"][:] = cells
    report = absent_mark_check.check_absent_marks(store.path)
    assert [r["latest_apply_id"] for r in report["zarr_marked_receipt_not"]] == ["draw"]
    assert absent_mark_check.main(["--store", str(store.path), "--task-id", "no-such-task"]) == 2


def test_a_marked_save_re_saved_by_the_rebase_tool_and_applied_on_behalf_keeps_its_mark(seeded_store):
    path, store, tasks, shape = seeded_store
    with _running_server(store, user=USER) as base:
        eye = Editor(base, store, tasks["missing"])
        assert eye.save(EMPTY_ROW, np.zeros(shape, np.uint8), marked_absent=True)[0] == 200
        # Another component's Apply moves the run's revision past the marked save.
        body = Editor(base, store, tasks["subject_body"])
        column = list(_run(path).attrs["mask_labels"]).index("subject_body")
        edited = np.asarray(_run(path)["masks_roi"][0, column]).copy()
        edited[0, 0] = 1
        assert body.save(0, edited)[0] == 200 and body.apply("body-1")[0] == 200
        for editor in (eye, body):
            store.close_session(session_id=editor.session.session_id, user=USER)

    plan = rebase_plan(store.path, tasks["missing"], None)
    assert plan["ok"], plan["refusals"]
    assert [row["roi_idx"] for row in plan["stale_rows"]] == [EMPTY_ROW]
    report = rebase_stale_saves(store.path, tasks["missing"], None, actor="operator", skip_backup=True)
    assert report["outcome"] == {"ok": True, "rebased_rows": 1, "row_count": 1, "failures": []}
    payload = json.loads(store.conn.execute(
        "SELECT payload_json FROM labeling_session_checkpoints WHERE task_id = ? AND state = 'active';",
        (tasks["missing"],),
    ).fetchone()[0])
    assert payload[web_mask_absent.PAYLOAD_KEY] is True

    applied = apply_on_behalf(store.path, tasks["missing"], actor="operator", skip_backup=True)["outcome"]
    assert applied["ok"] and applied["applied_checkpoint_count"] == 1, applied
    assert _cell(path, "marked_absent", "eye_left") is True


# --- review findings on the first version (2027-01-01) ---------------------------


def _remove_seed_validity(path):
    run = zarr.open_group(str(path), mode="r+", use_consolidated=False)[f"refined_subject_masks_runs/{EDITABLE}"]
    del run.attrs["seed_validity"]
    del run["seed_valid"]


def _change_seed_valid(path):
    run = zarr.open_group(str(path), mode="r+", use_consolidated=False)[f"refined_subject_masks_runs/{EDITABLE}"]
    cells = np.asarray(run["seed_valid"][:])
    cells[0, 0] = not cells[0, 0]
    run["seed_valid"][:] = cells


@pytest.mark.parametrize("damage", [_remove_seed_validity, _change_seed_valid],
                         ids=["seed validity removed", "seed_valid no longer matches its record"])
def test_a_run_whose_row_validity_cannot_be_read_still_opens_and_only_completion_is_refused(seeded, damage):
    """Before the fix the eye tasks answered 404 and dropped the connection on such a run."""
    from fisheye.shared import subject_mask_seed_validity as sv

    path, store, tasks, base, shape = seeded
    damage(path)
    with pytest.raises(sv.SeedValidityError) as refused:
        sv.refined_run_row_validity_terms(_run(path), None, ["eye_left"])
    reason = str(refused.value)

    for kind in ("missing", "seeded"):
        editor = Editor(base, store, tasks[kind])
        shown = editor.current()  # /nav is not needed to open; /roi/current answers 200
        status, out = request(base, editor.route + "/nav", {"roi_idx": int(shown["roi_idx"])})
        assert status == 200, out
        status, out = request(base, editor.route + "/state")
        assert status == 200, out
        guard = shown["state"]["component_review_completion_guard"]
        assert guard["ready"] is False and guard["not_ready_reason"] == web_mask_absent.UNREADABLE_REASON
        assert guard["required_action"] == web_mask_absent.UNREADABLE_ACTION
        assert guard["row_validity_error"] == reason and "unlabelled_rows" not in guard
        refusal = check_task_completion_ready(store, store.get_task(tasks[kind]))
        assert refusal.ready is False and refusal.error == web_mask_absent.UNREADABLE_REASON
        assert reason in refusal.details and "Ask an administrator" in refusal.details
        status, out = request(base, f"/api/sessions/{editor.session.session_id}/complete", {})
        assert status == 409 and out["error"] == web_mask_absent.UNREADABLE_REASON, out
        assert store.get_task(tasks[kind])["state"] == "pending"
    # The body cannot be marked and is not asked.
    body = Editor(base, store, tasks["subject_body"])
    assert body.current()["state"]["component_review_completion_guard"]["not_ready_reason"] == (
        "component_review_pending")


def test_a_stored_mark_that_cannot_be_read_is_said_on_the_row_and_the_row_opens(seeded, monkeypatch):
    from fisheye.shared import subject_mask_seed_validity as sv

    path, store, tasks, base, shape = seeded

    def refuse(*_args, **_kwargs):
        raise sv.MarkedAbsentError("marked_absent has 2 rows, not 3")

    monkeypatch.setattr(sv, "marked_absent_cells", refuse)
    shown = Editor(base, store, tasks["missing"]).current(EMPTY_ROW)
    assert shown["absent_mark"] == {
        "markable": True, "applied": False, "saved": None, "marked": False,
        "unreadable": "marked_absent has 2 rows, not 3",
    }


def test_removing_a_mark_with_an_empty_save_is_refused_where_the_row_would_count_as_labelled(seeded):
    """On a row whose seed had pixels the mark erased them; an empty save without the mark would
    leave pixels 0, edit_applied true, no mark: an empty row that counts as labelled."""
    path, store, tasks, base, shape = seeded
    editor = Editor(base, store, tasks["seeded"])
    row = int(editor.current()["roi_idx"])
    assert row != EMPTY_ROW and _cell(path, "seed_valid", "eye_left", row) is True
    empty = np.zeros(shape, np.uint8)
    assert editor.save(row, empty, marked_absent=True)[0] == 200

    # While the mark is only saved: the same refusal (the saved mark is what Apply would write).
    status, out = editor.save(row, empty)
    assert status == 400 and "To remove the mark, draw eye_left and save" in json.dumps(out)
    assert editor.apply("mark-1")[0] == 200
    assert _cell(path, "marked_absent", "eye_left", row) is True and _cell(path, "edit_applied", "eye_left", row) is True

    status, out = editor.save(row, empty)
    assert status == 400 and "would leave an empty row that counts as labelled" in json.dumps(out)
    assert store.count_unapplied_session_checkpoints(task_id=tasks["seeded"]) == 0
    # A plain save of the still-empty row that keeps the mark is accepted, and so is a drawing.
    assert editor.save(row, empty, marked_absent=True)[0] == 200
    assert editor.save(row, _drawn(shape))[0] == 200 and editor.apply("draw")[0] == 200
    assert _cell(path, "marked_absent", "eye_left", row) is False
    column = list(_run(path).attrs["mask_labels"]).index("eye_left")
    assert np.asarray(_run(path)["masks_roi"][row, column]).any()
    # An empty save on a row that is not marked is what it always was.
    other = Editor(base, store, tasks["seeded"])
    assert other.save(row, empty)[0] == 200


def test_the_save_event_records_the_mark(seeded):
    path, store, tasks, base, shape = seeded
    editor = Editor(base, store, tasks["missing"])
    empty = np.zeros(shape, np.uint8)
    assert editor.save(EMPTY_ROW, empty, marked_absent=True)[0] == 200
    assert editor.save(EMPTY_ROW, _drawn(shape))[0] == 200
    events = store.list_events(task_id=tasks["missing"], event_type="checkpoint_subject_mask_roi")
    flags = sorted(
        (event["created_at_utc"], event["after"].get(web_mask_absent.PAYLOAD_KEY)) for event in events)
    assert [flag for _, flag in flags] == [True, None]


def test_a_discarded_marked_save_is_not_listed_as_waiting_to_be_applied(seeded):
    path, store, tasks, base, shape = seeded
    editor = Editor(base, store, tasks["missing"])
    assert editor.save(EMPTY_ROW, np.zeros(shape, np.uint8), marked_absent=True)[0] == 200
    (save,) = absent_mark_check.check_absent_marks(store.path)["unapplied_marked_saves"]
    store.discard_session_checkpoints(
        task_id=tasks["missing"], checkpoint_ids=[save["checkpoint_id"]], user=USER, reason="saved by mistake")
    report = absent_mark_check.check_absent_marks(store.path)
    assert report["unapplied_marked_saves"] == [] and report["summary"]["unapplied_marked_saves"] == 0


def test_the_rebase_tool_reports_a_re_saved_row_that_lost_its_mark(seeded_store, monkeypatch):
    path, store, tasks, shape = seeded_store
    with _running_server(store, user=USER) as base:
        eye = Editor(base, store, tasks["missing"])
        assert eye.save(EMPTY_ROW, np.zeros(shape, np.uint8), marked_absent=True)[0] == 200
        body = Editor(base, store, tasks["subject_body"])
        column = list(_run(path).attrs["mask_labels"]).index("subject_body")
        edited = np.asarray(_run(path)["masks_roi"][0, column]).copy()
        edited[0, 0] = 1
        assert body.save(0, edited)[0] == 200 and body.apply("body-1")[0] == 200
        for editor in (eye, body):
            store.close_session(session_id=editor.session.session_id, user=USER)

    real = LabelingStore.upsert_session_checkpoint

    def without_the_mark(self, **kwargs):
        kwargs["payload"] = {k: v for k, v in kwargs["payload"].items() if k != web_mask_absent.PAYLOAD_KEY}
        return real(self, **kwargs)

    monkeypatch.setattr(LabelingStore, "upsert_session_checkpoint", without_the_mark)
    report = rebase_stale_saves(store.path, tasks["missing"], None, actor="operator", skip_backup=True)
    assert report["outcome"]["ok"] is False and report["outcome"]["rebased_rows"] == 0


def test_a_part_that_cannot_be_marked_is_never_asked_for_its_rows(monkeypatch):
    """The body is complete without marks even where a row of it is not seed-valid."""
    from fisheye.shared import subject_mask_seed_validity as sv

    def not_called(*_args, **_kwargs):
        raise AssertionError("row validity was read for a part that cannot be marked")

    monkeypatch.setattr(sv, "refined_run_row_validity_terms", not_called)
    body = SimpleNamespace(component_name="subject_body")
    assert web_mask_absent.unsupervised_rows(body) == [] and web_mask_absent.completion_block(body) is None
