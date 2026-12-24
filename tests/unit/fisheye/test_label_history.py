"""Read-only label history: applied versions per row and rebuilds, from Apply receipts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fisheye.labeling import label_history, web
from fisheye.labeling.label_history import HistoryError, label_history as history, rebuild_labels
from tests.unit.fisheye.test_labeling_web_routes import _running_server
from tests.unit.fisheye.test_mask_tail_apply_refresh import browser_context, reviewed_archive  # noqa: F401
from tests.unit.fisheye.test_peer_review import _store_digest, _tree_digest
from tests.unit.fisheye.test_web_mask_tail_apply_integration import request


def _binary(mask) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8)


@pytest.fixture
def applied_twice(reviewed_archive, tmp_path):
    """Through the editor's own routes: row 0 applied in a1 and again in a2, row 1 in a2 only,
    then row 1 saved once more and left unapplied."""

    path, root, initial = reviewed_archive
    store, _runtime = browser_context(reviewed_archive, tmp_path)
    store.upsert_labeling_user(user_id="reviewer", status="active")
    mask_run = root[initial["paths"]["mask_edit"]]

    def edited(roi, rows, cols):
        mask = np.asarray(mask_run["masks_roi"][roi, 0]).copy()
        mask[rows, cols] = 1
        return mask

    first0 = edited(0, slice(2, 6), slice(2, 8))
    second0, first1 = edited(0, slice(20, 30), slice(20, 40)), edited(1, slice(4, 9), slice(100, 107))
    unapplied1 = edited(1, slice(40, 50), slice(40, 50))
    session = store.create_session(task_id="original-mask", user="reviewer")
    route = f"/api/sessions/{session.session_id}/subject-mask"

    def save(base, position, mask):
        status, nav = request(base, route + "/nav", {"position": position})
        assert status == 200, nav
        status, out = request(
            base, route + "/save", {"mask": web._raw_array_payload(mask), "target_token": nav["state"]["target_token"]}
        )
        assert status == 200, out
        return out

    def apply(base, apply_id, out):
        status, result = request(base, route + "/apply", {"apply_id": apply_id, "target_token": out["state"]["target_token"]})
        assert status == 200, result

    with _running_server(store, user="reviewer") as base:
        apply(base, "a1", save(base, 0, first0))
        save(base, 0, second0)
        apply(base, "a2", save(base, 1, first1))
        save(base, 1, unapplied1)
    store.close_session(session_id=session.session_id, user="reviewer")
    try:
        yield store, Path(path), {"first0": first0, "second0": second0, "first1": first1, "unapplied1": unapplied1}
    finally:
        store.close()


def test_versions_list_every_apply_of_a_row_and_no_unapplied_save(applied_twice):
    store, path, _masks = applied_twice
    archive_before, store_before = _tree_digest(path), _store_digest(store.path)
    report = history(store.path, task_id="original-mask")
    assert (_tree_digest(path), _store_digest(store.path)) == (archive_before, store_before)

    assert report["summary"] == {"rows": 2, "versions": 3, "rows_with_more_than_one_version": 1, "applies": 2}
    rows = {row["roi_idx"]: row for row in report["rows"]}
    assert [(v["version"], v["apply_id"], v["user"], v["chain"]) for v in rows[0]["versions"]] == [
        (1, "a1", "reviewer", label_history.CHAIN_FIRST),
        (2, "a2", "reviewer", label_history.CHAIN_FOLLOWS),
    ]
    # Row 1's later save was never applied, so it is not a version.
    assert [(v["version"], v["apply_id"]) for v in rows[1]["versions"]] == [(1, "a2")]
    first, second = rows[0]["versions"]
    assert first["edit_revision_after"] < second["edit_revision_after"]
    assert first["label_sha256"] != second["label_sha256"] and second["base_sha256"] == first["label_sha256"]
    assert {row["component_name"] for row in report["rows"]} == {"subject_body"}
    assert [(a["apply_id"], a["rows_in_scope"], a["receipt_completeness"]) for a in report["applies"]] == [
        ("a1", 1, "matches_apply_event"), ("a2", 2, "matches_apply_event"),
    ]
    assert report["warnings"] == [] and report["limits"] == list(label_history.LIMITS)
    # The same rows are found by Zarr path, and a row filter narrows them.
    by_zarr = history(store.path, zarr_path=str(path), run=rows[0]["target_run_path"].split("/")[1], roi_idx=0)
    assert [row["roi_idx"] for row in by_zarr["rows"]] == [0] and by_zarr["summary"]["versions"] == 2


def test_rebuild_gives_the_labels_after_each_apply_and_writes_only_its_output(applied_twice, tmp_path):
    store, path, masks = applied_twice
    archive_before, store_before = _tree_digest(path), _store_digest(store.path)

    after_first = rebuild_labels(store.path, tmp_path / "a1", as_of_apply="a1", task_id="original-mask")
    labels = np.load(tmp_path / "a1" / "labels.npz")
    assert labels["roi_idx__subject_body"].tolist() == [0]
    np.testing.assert_array_equal(labels["masks__subject_body"][0], _binary(masks["first0"]))
    assert after_first["summary"]["rows_from_applied_versions"] == 1
    # Row 1 was first applied later: its pixels at this point are not in the store.
    assert [(r["roi_idx"], r["first_apply_id"]) for r in after_first["rows_first_applied_later_not_in_store"]] == [(1, "a2")]
    assert json.loads((tmp_path / "a1" / "manifest.json").read_text())["as_of"]["apply_id"] == "a1"

    after_second = rebuild_labels(store.path, tmp_path / "a2", as_of_apply="a2", task_id="original-mask")
    labels = np.load(tmp_path / "a2" / "labels.npz")
    assert labels["roi_idx__subject_body"].tolist() == [0, 1]
    np.testing.assert_array_equal(labels["masks__subject_body"][0], _binary(masks["second0"]))
    np.testing.assert_array_equal(labels["masks__subject_body"][1], _binary(masks["first1"]))
    assert [(r["roi_idx"], r["version"], r["apply_id"]) for r in after_second["rows"]] == [(0, 2, "a2"), (1, 1, "a2")]
    assert after_second["rows_first_applied_later_not_in_store"] == []

    # A time between the two Applies gives the first Apply's labels; a time before both gives none.
    between = after_first["as_of"]["time_utc"]
    by_time = rebuild_labels(store.path, tmp_path / "t", as_of_time=between, task_id="original-mask")
    assert [(r["roi_idx"], r["apply_id"]) for r in by_time["rows"]] == [(0, "a1")]
    before = rebuild_labels(store.path, tmp_path / "early", as_of_time="2000-01-01T00:00:00", task_id="original-mask")
    assert before["rows"] == [] and len(before["rows_first_applied_later_not_in_store"]) == 2
    assert before["limits"] == list(label_history.LIMITS)

    assert (_tree_digest(path), _store_digest(store.path)) == (archive_before, store_before)


def test_rebuild_refuses_zarr_trees_used_directories_and_unknown_applies(applied_twice, tmp_path):
    store, path, _masks = applied_twice
    with pytest.raises(HistoryError, match="inside a Zarr tree"):
        rebuild_labels(store.path, path / "history", as_of_apply="a1", task_id="original-mask")
    assert not (path / "history").exists()
    used = tmp_path / "used"
    used.mkdir()
    (used / "notes.txt").write_text("keep")
    with pytest.raises(HistoryError, match="not empty"):
        rebuild_labels(store.path, used, as_of_apply="a1", task_id="original-mask")
    rebuild_labels(store.path, used, as_of_apply="a1", task_id="original-mask", overwrite=True)
    assert (used / "notes.txt").read_text() == "keep" and (used / "manifest.json").is_file()
    with pytest.raises(HistoryError, match="no applied rows"):
        rebuild_labels(store.path, tmp_path / "x", as_of_apply="nope", task_id="original-mask")
    with pytest.raises(HistoryError, match="either an Apply id or a time"):
        rebuild_labels(store.path, tmp_path / "x", task_id="original-mask")
    with pytest.raises(HistoryError, match="No task matches"):
        history(store.path, task_id="missing-task")


def _keypoint_entry(roi, apply_id, before, after, before_sha, after_sha, user="reviewer"):
    def state(points):
        return {"fields": {"keypoints_roi": points}, "roi_idx": roi, "schema": "test"}

    return {
        "checkpoint_id": f"kp-{roi}", "task_id": "original-pose", "recording_id": "rec", "user": user,
        "workflow_kind": "keypoints", "component_name": "keypoints", "roi_idx": roi, "apply_id": apply_id,
        "state": "applied", "target_run_path": "refined_keypoints_runs/pose_edit",
        "payload": {"operation": "replace_points", "points": after},
        "metadata": {
            "binding": {
                "expected_row_state": state(before), "expected_row_state_sha256": before_sha,
                "row_identity": {"frame_idx": 100 + roi, "roi_idx": roi},
            },
            "intended_row_state": state(after), "intended_row_state_sha256": after_sha,
        },
    }


def _insert_receipt(store, apply_id, applied_at, revisions, entries, *, event_count=None):
    store.conn.execute(
        """
        INSERT INTO labeling_checkpoint_apply_receipts (
            apply_id, task_id, component_name, state, checkpoint_count, checkpoints_json,
            claimed_at_utc, applied_at_utc, edit_revision_before, edit_revision_after
        ) VALUES (?, 'original-pose', 'keypoints', 'applied', ?, ?, ?, ?, ?, ?);
        """,
        (apply_id, len(entries), json.dumps(entries), applied_at, applied_at, *revisions),
    )
    store.conn.commit()
    if event_count is not None:
        store.record_event(
            task_id="original-pose", recording_id="rec", user="reviewer",
            event_type="apply_keypoint_session_checkpoints",
            after={"apply_id": apply_id, "applied_checkpoint_count": event_count},
        )


def test_keypoint_versions_chain_and_rebuild_use_the_recorded_before_state(applied_twice, tmp_path, capsys):
    store, path, _masks = applied_twice
    a, b, c, outside = [[1.0, 1.0], [2.0, 2.0]], [[1.5, 1.0], [2.0, 2.0]], [[9.0, 9.0], [2.0, 2.0]], [[7.0, 7.0], [2.0, 2.0]]
    # k1 holds one row though its Apply event counted two: a backfilled receipt that lost a row.
    _insert_receipt(store, "k1", "2026-01-01T00:00:00+00:00", (0, 1), [_keypoint_entry(0, "k1", a, b, "ha", "hb")], event_count=2)
    # k2 edits row 0 from a state nobody applied here (an edit outside the app), and row 3 for the first time.
    _insert_receipt(store, "k2", "2026-01-02T00:00:00+00:00", (1, 2), [
        _keypoint_entry(0, "k2", outside, c, "h-outside", "hc"), _keypoint_entry(3, "k2", a, b, "ha", "hb"),
    ])
    report = history(store.path, task_id="original-pose")
    rows = {row["roi_idx"]: row for row in report["rows"]}
    assert [v["chain"] for v in rows[0]["versions"]] == [label_history.CHAIN_FIRST, label_history.CHAIN_DIFFERS]
    assert rows[0]["row_identity"] == {"frame_idx": 100, "roi_idx": 0}
    completeness = {a["apply_id"]: a["receipt_completeness"] for a in report["applies"]}
    assert completeness == {"k1": "fewer_than_apply_event", "k2": "no_apply_event"}
    assert len(report["warnings"]) == 1 and "holds 1 rows but its Apply event counted 2" in report["warnings"][0]

    manifest = rebuild_labels(store.path, tmp_path / "k1", as_of_apply="k1", task_id="original-pose")
    labels = np.load(tmp_path / "k1" / "labels.npz")
    assert labels["keypoints_roi_idx"].tolist() == [0, 3]
    np.testing.assert_array_equal(labels["keypoints_roi"], np.asarray([b, a]))
    # Row 3 was not applied yet: its state then is what its first later Apply recorded it started from.
    assert labels["keypoints_source"].tolist() == ["applied_version", "state_before_first_later_apply"]
    assert manifest["summary"]["keypoint_rows_from_state_before_first_later_apply"] == 1
    states = [json.loads(line) for line in (tmp_path / "k1" / "keypoint_row_states.jsonl").read_text().splitlines()]
    assert [s["row_state"]["fields"]["keypoints_roi"] for s in states] == [b, a]

    # The whole Zarr holds a mask run and a keypoint run: a rebuild needs one of them named.
    with pytest.raises(HistoryError, match="one run on one Zarr"):
        rebuild_labels(store.path, tmp_path / "both", as_of_time="2030-01-01T00:00:00Z", zarr_path=str(path))
    assert label_history.main([
        "--store", str(store.path), "rebuild", "--zarr", str(path), "--run", "pose_edit",
        "--as-of-time", "2030-01-01T00:00:00Z", "--output-dir", str(tmp_path / "cli"),
    ]) == 0
    np.testing.assert_array_equal(np.load(tmp_path / "cli" / "labels.npz")["keypoints_roi"], np.asarray([c, b]))
    capsys.readouterr()

    assert label_history.main(["--store", str(store.path), "versions", "--task-id", "original-pose", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["versions"] == 3
    assert label_history.main(["--store", str(store.path), "versions", "--task-id", "original-pose"]) == 0
    text = capsys.readouterr().out
    assert "v2" in text and label_history.CHAIN_DIFFERS in text and "Limits:" in text
    assert label_history.main(["--store", str(store.path), "versions", "--task-id", "missing"]) == 2
    assert "No task matches" in capsys.readouterr().err


def test_a_run_recreated_with_a_lower_revision_is_ordered_by_time_and_warned(applied_twice):
    store, _path, _masks = applied_twice
    a, b, c = [[1.0, 1.0]], [[2.0, 2.0]], [[3.0, 3.0]]
    _insert_receipt(store, "late-low", "2026-02-02T00:00:00+00:00", (0, 1), [_keypoint_entry(5, "late-low", b, c, "hb", "hc")])
    _insert_receipt(store, "early-high", "2026-02-01T00:00:00+00:00", (6, 7), [_keypoint_entry(5, "early-high", a, b, "ha", "hb")])
    report = history(store.path, task_id="original-pose", roi_idx=5)
    assert [v["apply_id"] for v in report["rows"][0]["versions"]] == ["early-high", "late-low"]
    assert len(report["warnings"]) == 1 and "time order is used" in report["warnings"][0]
