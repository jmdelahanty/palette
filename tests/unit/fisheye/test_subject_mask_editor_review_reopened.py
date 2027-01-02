"""The mask editor tells the labeler when an Apply reopened an approved review.

Runs the real script in the Node stand-in used by the copy-previous test, with
an /apply answer added.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from tests.unit.fisheye.test_subject_mask_editor_copy_previous import HARNESS as BASE_HARNESS
from tests.unit.fisheye.test_subject_mask_editor_copy_previous import SCRIPT, _row

_EDITS = (
    ("    return {ok:true,body:rowPayload()};}});",
     "    if(url.endsWith(\"/apply\"))return {ok:true,body:{ok:true,result:input.applyResult,state:input.applyState}};\n"
     "    return {ok:true,body:rowPayload()};}});"),
    ("unsaved:run(\"hasUnsavedEdits()\"),saves:saves.length};",
     "unsaved:run(\"hasUnsavedEdits()\"),saves:saves.length,"
     "review:run(\"(payload.state.component_review_status||{}).state||null\")};"),
)


def _run(steps, apply_result, apply_state):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for the mask editor regression")
    harness = BASE_HARNESS
    for old, new in _EDITS:
        assert harness.count(old) == 1, old
        harness = harness.replace(old, new)
    rows = [_row(7, np.zeros((12, 16), np.uint8))]
    result = subprocess.run(
        [node, "-e", harness, str(SCRIPT)],
        input=json.dumps({"rows": rows, "steps": steps, "applyResult": apply_result, "applyState": apply_state}),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    out = json.loads(result.stdout)
    assert out["errors"] == []
    return out


APPLIED = {"applied_checkpoint_count": 2, "edit_revision_before": 4, "edit_revision_after": 5, "qc_status": "complete"}


def test_apply_reports_a_reopened_review_and_shows_the_new_state():
    reopened = {**APPLIED, "review_reopened": {"component_name": "subject_body", "state": "needs_review",
                                               "run_state_before": "approved", "task_state_before": None,
                                               "changed_row_count": 2, "changed_rows": [3, 9]}}
    state = {"component_review_status": {"state": "needs_review"}, "qc_status": "complete",
             "component_review_completion_guard": {"ready": True}}
    out = _run([{"name": "open"}, {"name": "applied", "run": "applySavedEdits()"}], reopened, state)
    assert out["open"]["review"] is None
    assert "This component was approved; 2 edited row(s) set the review back to needs_review" in out["applied"]["status"]
    # When only the task's own approval was withdrawn, the sentence does not say the part was approved.
    only_task = {**APPLIED, "review_reopened": {**reopened["review_reopened"], "run_state_before": "pending",
                                                "task_state_before": "approved"}}
    out_task = _run([{"name": "applied", "run": "applySavedEdits()"}], only_task, state)
    assert "This task's rows were approved; 2 edited row(s) set the review back" in out_task["applied"]["status"]
    assert "This component was approved" not in out_task["applied"]["status"]
    assert "Approve again" in out["applied"]["status"] and out["applied"]["review"] == "needs_review"


def test_apply_without_a_reopened_review_says_nothing_about_it():
    out = _run([{"name": "applied", "run": "applySavedEdits()"}], {**APPLIED, "review_reopened": None},
               {"qc_status": "complete", "component_review_completion_guard": {"ready": True}})
    assert "Applied 2 saved edit(s)" in out["applied"]["status"] and "needs_review" not in out["applied"]["status"]
