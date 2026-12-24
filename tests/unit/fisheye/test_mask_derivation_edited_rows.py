"""The mask Apply effect judges only rows the Apply path marked edited.

``check_mask_derivation_rows`` must give exactly the full check's answer for
its rows; ``mask_derivation_edited_rows`` names the candidates from
``edit_applied`` or says why it cannot. Real generator, mask editor writer
(the one the browser Apply calls), store and effect on ``tmp_path`` stores.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.labeling.web_keypoint_mask_reapproval import (
    EDITED_ROWS_PATH,
    FULL_PATH,
    TASK_OFFER_EVENT,
    TASK_SCOPE_KEY,
    apply_effect_mask_derivation,
    capped_row_list,
    mask_reapproval_request,
)
from fisheye.labeling.web_mask_tail_refresh import refresh_training_tail_after_mask_apply
from fisheye.labeling.web_runtimes import _keypoint_runtime_state
from fisheye.training.mask_derivation_currency import (
    CURRENT,
    OUTDATED,
    OutdatedMaskDerivationError,
    check_mask_derivation,
    check_mask_derivation_rows,
    mask_derivation_edited_rows,
    mask_derivation_row_digests,
    reapprove_mask_derived_rows,
    require_current_mask_derivation,
)
from fisheye.tune import keypoint_review_backend as backend
from fisheye.tune import refined_subject_mask_review as review_mod
from tests.unit.fisheye.test_mask_derivation_currency import (  # noqa: F401
    BODY,
    LEFT,
    SWIM,
    _root,
    keypoint_version,
    mask_version,
    scratch,
)
from tests.unit.fisheye.test_web_keypoint_mask_reapproval import (
    RECORDING,
    _keypoint_task,
    _mask_runtime,
    _paint,
    _reapproval_tasks,
    _runtime,
    _stamp_revision,
    _store,
    _view,
)


def _apply(path, edit, row, channel, y, x):
    """Flip one pixel through the mask editor's writer, as the browser Apply does."""
    root = review_mod.open_zarr_root(str(path), mode="a")
    source, refined = review_mod.prepare_refined_subject_run(root, refined_run=edit.split("/")[1])
    stack = np.asarray(refined.group["masks_roi"][row:row + 1], dtype=np.uint8).copy()
    stack[0, channel, y, x] = 1 - stack[0, channel, y, x]
    review_mod._apply_refined_subject_roi_rows(
        source=source, refined=refined, roi_indices=[row], edited_masks_batch=stack,
        component_names=(refined.component_names[channel],),
    )


def _summary(check):
    return (
        check.status,
        [row.as_dict() for row in check.outdated_rows],
        [row.as_dict() for row in check.reapproved_rows],
    )


def _same_as_full(path, run, store=None):
    """The effect's answer equals the full check's; returns the comparison record."""
    root = _root(path)
    store = store or SimpleNamespace(list_tasks=lambda **_: [])
    check, comparison = apply_effect_mask_derivation(
        store, root, run, recording_id=RECORDING, archive=str(path.resolve())
    )
    assert _summary(check) == _summary(check_mask_derivation(root, run))
    return check, comparison


@pytest.fixture(params=["keypoints", "masks"])
def version(request, keypoint_version, mask_version):
    return keypoint_version if request.param == "keypoints" else mask_version


def test_edited_rows_give_the_full_answer_with_and_without_a_reapproval_record(version):
    path, result, run = version
    edit = result["paths"]["mask_edit"]
    check, comparison = _same_as_full(path, run)
    assert check.status == CURRENT
    assert comparison == {
        "comparison_path": EDITED_ROWS_PATH, "candidate_row_count": 0,
        "row_count": 3, "fallback_reason": None,
    }
    _apply(path, edit, 0, BODY, 60, 64)
    _apply(path, edit, 2, SWIM, 43, 64)
    check, comparison = _same_as_full(path, run)
    assert check.status == OUTDATED and [r.roi_idx for r in check.outdated_rows] == [0, 2]
    assert comparison["candidate_row_count"] == 2
    # A record whose digests still match: the rows are accepted, not outdated.
    root = _root(path, "a")
    reapprove_mask_derived_rows(
        root, run, reviewer="r", served_digests=mask_derivation_row_digests(root, run, [0, 2])
    )
    check, _ = _same_as_full(path, run)
    assert check.status == CURRENT and [r.roi_idx for r in check.reapproved_rows] == [0, 2]
    # One recorded row edited again no longer matches: outdated again.
    _apply(path, edit, 2, SWIM, 44, 64)
    check, _ = _same_as_full(path, run)
    assert [r.roi_idx for r in check.outdated_rows] == [2]
    assert [r.roi_idx for r in check.reapproved_rows] == [0]
    # Reverting a row to the sealed pixels through the editor clears its edit.
    _apply(path, edit, 0, BODY, 60, 64)
    edited, reason = mask_derivation_edited_rows(_root(path), run)
    assert reason is None and edited == [2]
    _same_as_full(path, run)


def test_a_version_with_two_compared_runs_takes_the_full_check(mask_version, scratch):
    from fisheye.training import native_mask_tail_review as native

    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    second = native.generate_native_mask_review(
        archive=path, mask_run="masks", version="m2", head_source="masks", apply=True,
        scratch_root=scratch, refined_mask_run=edit.split("/")[1],
    )
    other = second["paths"]["pose_edit"].split("/")[1]
    assert len(check_mask_derivation(_root(path), other).compared_runs) == 2
    _apply(path, edit, 1, LEFT, 26, 58)
    check, comparison = _same_as_full(path, other)
    assert check.status == OUTDATED and [r.roi_idx for r in check.outdated_rows] == [1]
    assert comparison["comparison_path"] == FULL_PATH
    assert f"editable mask run {edit} was not seeded from the sealed masks" in comparison["fallback_reason"]
    # The version paired with that run alone still takes the shortcut.
    assert _same_as_full(path, run)[1]["comparison_path"] == EDITED_ROWS_PATH


def test_a_row_of_the_open_reapproval_task_stays_a_candidate(mask_version, tmp_path):
    path, result, run = mask_version
    store = _store(tmp_path, "alice")
    _keypoint_task(store, path, run, "open-task", "alice", rows=[1])
    task = store.get_task("open-task")
    store.upsert_task(**{
        key: task[key] for key in ("task_id", "recording_id", "workflow_kind", "run_name")
    }, scope={**task["scope"], TASK_SCOPE_KEY: {"source_mask_run": result["paths"]["mask_edit"]}})
    _paint(path, result["paths"]["mask_edit"], 1, LEFT, 26, 58)  # edit_applied stays false
    assert mask_derivation_edited_rows(_root(path), run) == ([], None)
    check, comparison = _same_as_full(path, run, store)
    assert [r.roi_idx for r in check.outdated_rows] == [1]
    assert comparison["candidate_row_count"] == 1
    store.close()


def test_a_direct_write_is_missed_by_the_effect_and_caught_everywhere_else(mask_version, tmp_path):
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 2, LEFT, 26, 58)  # bypasses the editor: edit_applied stays false
    root = _root(path)
    check, comparison = apply_effect_mask_derivation(
        SimpleNamespace(list_tasks=lambda **_: []), root, run,
        recording_id=RECORDING, archive=str(path.resolve()),
    )
    assert comparison["comparison_path"] == EDITED_ROWS_PATH
    assert check.status == CURRENT  # pinned: the shortcut misses it
    assert [r.roi_idx for r in check_mask_derivation(root, run).outdated_rows] == [2]
    store = _store(tmp_path, "alice")
    _keypoint_task(store, path, run, "kp", "alice")
    runtime, session = _runtime(store, "kp", "alice")
    notice = _keypoint_runtime_state(runtime, backend, store=store)["mask_derivation"]
    assert [r["roi_idx"] for r in notice["outdated_rows"]] == [2]
    refused = mask_reapproval_request(
        store=store, runtime=runtime, backend_module=backend, session=session, user="alice"
    )
    assert [r["roi_idx"] for r in refused["payload"]["rows_not_viewed"]] == [2]
    with pytest.raises(OutdatedMaskDerivationError):
        require_current_mask_derivation(_root(path), run)
    # The effect opens no task for it.
    _stamp_revision(path, edit, 1, "apply-1")
    mask_store_runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=mask_store_runtime, apply_id="apply-1", expected_mask_revision=1
    )
    assert "tail_refresh_tasks" not in offer and _reapproval_tasks(store) == []
    store.close()


def _break_edit_applied(group, fault):
    rows, channels = group["masks_roi"].shape[:2]
    del group["edit_applied"]
    if fault == "missing":
        return "has no edit_applied"
    if fault == "shape":
        group.create_array("edit_applied", data=np.zeros(rows, dtype=bool))
        return "edit_applied has shape"
    if fault == "dtype":
        group.create_array("edit_applied", data=np.zeros((rows, channels), dtype=np.uint8))
        return "edit_applied is uint8, not bool"
    group.create_array("edit_applied", data=np.zeros((rows + 1, channels), dtype=bool))
    return f"edit_applied has {rows + 1} rows, masks_roi {rows}"


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype", "rows"])
def test_an_unusable_edit_applied_falls_back_to_the_full_check(mask_version, tmp_path, fault):
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    _paint(path, edit, 0, LEFT, 26, 58)  # found only by the full check
    expected = _break_edit_applied(_root(path, "a")[edit], fault)
    store = _store(tmp_path, "alice")
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )
    (offered,) = offer["tail_refresh_tasks"]
    full = [r.roi_idx for r in check_mask_derivation(_root(path), run).outdated_rows]
    assert store.get_task(offered["task_id"])["scope"]["target_roi_indices"] == full == [0]
    (event,) = store.list_events(task_id="mask-task", event_type=TASK_OFFER_EVENT)
    (entry,) = event["after"]["versions"]
    assert entry["comparison_path"] == FULL_PATH and expected in entry["fallback_reason"]
    assert entry["candidate_row_count"] == entry["row_count"] == 3
    store.close()


def test_the_offer_event_records_the_comparison_for_tasks_and_unapproved_counts(mask_version, tmp_path):
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    _apply(path, edit, 1, LEFT, 26, 58)
    store = _store(tmp_path, "alice")
    _stamp_revision(path, edit, 1, "apply-1")
    runtime = _mask_runtime(store, path, result)
    refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-1", expected_mask_revision=1
    )
    (event,) = store.list_events(task_id="mask-task", event_type=TASK_OFFER_EVENT)
    (entry,) = event["after"]["versions"]
    assert entry["task_opened"] is True and entry["outdated_row_count"] == 1
    assert (entry["comparison_path"], entry["candidate_row_count"], entry["row_count"]) == (
        EDITED_ROWS_PATH, 1, 3,
    )
    assert entry["fallback_reason"] is None
    # A version not approved: no task, and the offered count comes from the same comparison.
    from tests.unit.fisheye.test_web_keypoint_mask_reapproval import _set_state

    _set_state(path, run, "needs_review")
    _apply(path, edit, 2, LEFT, 26, 58)
    _stamp_revision(path, edit, 2, "apply-2")
    runtime = _mask_runtime(store, path, result)
    offer = refresh_training_tail_after_mask_apply(
        store=store, runtime=runtime, apply_id="apply-2", expected_mask_revision=2
    )
    assert offer["tail_refresh_outdated_unapproved"][0]["outdated_row_count"] == 2
    event = store.get_event_for_target(
        task_id="mask-task", event_type=TASK_OFFER_EVENT, target={"apply_id": "apply-2"}
    )
    (entry,) = event["after"]["versions"]
    assert entry["task_opened"] is False and entry["comparison_path"] == EDITED_ROWS_PATH
    assert entry["candidate_row_count"] == 2
    store.close()


# --------------------------------------------------------------------------
# What is read


@pytest.fixture
def mask_reads(monkeypatch):
    """Rows of every ``masks_roi`` read, by array path."""
    reads: dict[str, list[int]] = {}

    def rows_of(selection, length):
        first = selection[0] if isinstance(selection, tuple) else selection
        if isinstance(first, slice):
            return list(range(*first.indices(length)))
        if isinstance(first, (int, np.integer)):
            return [int(first)]
        return [int(v) for v in np.asarray(first).reshape(-1)]

    for method in ("get_basic_selection", "get_orthogonal_selection"):
        original = getattr(zarr.Array, method)

        def counted(self, selection, *args, _original=original, **kwargs):
            if str(self.path).endswith("masks_roi"):
                reads.setdefault(str(self.path), []).extend(rows_of(selection, self.shape[0]))
            return _original(self, selection, *args, **kwargs)

        monkeypatch.setattr(zarr.Array, method, counted)
    return reads


def test_the_shortcut_reads_only_candidate_rows_and_the_full_check_reads_all(mask_version, mask_reads):
    path, result, run = mask_version
    edit = result["paths"]["mask_edit"]
    _apply(path, edit, 1, LEFT, 26, 58)
    root = _root(path)
    mask_reads.clear()
    check_mask_derivation_rows(root, run, [1])
    assert mask_reads and all(set(rows) == {1} for rows in mask_reads.values())
    assert {p.split("/")[0] for p in mask_reads} == {"subject_mask_runs", "refined_subject_masks_runs"}
    mask_reads.clear()
    check_mask_derivation(root, run)
    assert all(set(rows) == {0, 1, 2} for rows in mask_reads.values())


# --------------------------------------------------------------------------
# Row lists in prose


def test_row_lists_in_text_are_capped_at_twenty():
    assert capped_row_list(range(20)) == ", ".join(str(i) for i in range(20))
    assert capped_row_list(range(21)) == ", ".join(str(i) for i in range(20)) + " and 1 more"
    assert capped_row_list(range(300)).endswith("18, 19 and 280 more")
    assert capped_row_list([]) == ""


def test_the_notice_message_names_at_most_twenty_rows():
    from fisheye.labeling.web_keypoint_mask_reapproval import _outdated_message

    check = SimpleNamespace(changed_channels=("eye_left",), head_source="masks")
    rows = [{"roi_idx": i} for i in range(300)]
    message, steps = _outdated_message(check, "approved", rows)
    assert "in 300 row(s): ROI 0, 1," in message
    assert "18, 19 and 280 more." in message and ", 20," not in message
    message, _ = _outdated_message(check, None, rows[:21])
    assert "ROI " + ", ".join(str(i) for i in range(20)) + " and 1 more." in message
    message, _ = _outdated_message(check, None, rows[:20])
    assert "ROI " + ", ".join(str(i) for i in range(20)) + ". " in message
