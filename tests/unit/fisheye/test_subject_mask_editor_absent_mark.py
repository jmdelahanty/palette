"""The absent-mark control in the shipped mask editor script.

Runs the real script in the Node stand-in used by the copy-previous test, with
the row payload and save recorder extended for the mark.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from tests.unit.fisheye.test_subject_mask_editor_copy_previous import HARNESS as BASE_HARNESS
from tests.unit.fisheye.test_subject_mask_editor_copy_previous import SCRIPT, _mask, _row

UNMARKED = '{markable:true,applied:false,saved:null,marked:false}'
_EDITS = (
    # Each row carries the mark state the server would send.
    ("return {ok:true,roi_idx:r.roi,",
     'return {ok:true,component_name:input.component||"eye_left",absent_mark:r.absent||' + UNMARKED + ",roi_idx:r.roi,"),
    # A save records the flag and becomes the row's saved state.
    ("saves.push({position,mask:body.mask.pixels});",
     "saves.push({position,mask:body.mask.pixels,marked:body.marked_absent===true,hasKey:'marked_absent' in body,"
     "advance:Boolean(body.advance)});"
     "input.rows[position].absent={markable:true,applied:false,saved:body.marked_absent===true,"
     "marked:body.marked_absent===true};"),
    ("unsaved:run(\"hasUnsavedEdits()\"),saves:saves.length};",
     "unsaved:run(\"hasUnsavedEdits()\"),saves:saves.length,last:saves[saves.length-1]||null,"
     "absentText:getNode(\"absent-mark-status\").textContent,absentButton:getNode(\"absent-mark-button\").innerHTML,"
     "absentHidden:getNode(\"absent-mark-controls\").hidden};"),
    ("confirm:()=>true}", "confirm:()=>input.confirm!==false}"),
    ("clearOperatorSupport(){},", "clearOperatorSupport(){},escapeSupportText:v=>String(v),"),
)


def _harness() -> str:
    harness = BASE_HARNESS
    for old, new in _EDITS:
        assert harness.count(old) == 1, old
        harness = harness.replace(old, new)
    return harness


def _run(rows, steps, **extra):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for the mask editor regression")
    result = subprocess.run(
        [node, "-e", _harness(), str(SCRIPT)], input=json.dumps({"rows": rows, "steps": steps, **extra}),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    out = json.loads(result.stdout)
    assert out["errors"] == []
    return out


EMPTY = np.zeros((12, 16), np.uint8)
DRAWN = _mask((12, 16), (2, 6, 3, 9))


def test_a_marks_an_empty_row_absent_and_a_plain_save_keeps_the_mark_while_the_mask_is_empty():
    out = _run([_row(7, EMPTY), _row(9, EMPTY)], [
        {"name": "open"},
        {"name": "marked", "press": "a"},
        {"name": "resaved", "press": "s"},
        {"name": "removed", "run": "toggleAbsentMark()"},
        {"name": "marked_next", "press": "A"},
    ])
    assert out["open"]["absentHidden"] is False and "Not marked" in out["open"]["absentText"]
    assert "Mark eye_left absent" in out["open"]["absentButton"]
    assert out["marked"]["last"] == {"position": 0, "mask": _row(7, EMPTY)["mask"], "marked": True, "hasKey": True,
                                     "advance": False}
    assert "Marked absent" in out["marked"]["absentText"] and out["marked"]["absentButton"] == "Remove absent mark"
    assert "marked absent" in out["marked"]["status"]
    # Saving the still-empty marked row again does not drop the mark.
    assert out["resaved"]["saves"] == 2 and out["resaved"]["last"]["marked"] is True
    # The button on a marked row removes the mark: an empty save without the field.
    assert out["removed"]["last"]["marked"] is False and out["removed"]["last"]["hasKey"] is False
    assert "Not marked" in out["removed"]["absentText"]
    # Shift+A marks and moves to the next row.
    assert out["marked_next"]["last"]["marked"] is True and out["marked_next"]["last"]["advance"] is True
    assert out["marked_next"]["roi"] == 9


def test_marking_a_drawn_row_asks_first_and_erases_only_on_yes():
    kept = _run([_row(7, DRAWN)], [{"name": "declined", "press": "a"}], confirm=False)
    assert kept["declined"]["saves"] == 0 and kept["declined"]["mask"] == DRAWN.ravel().tolist()
    assert "nothing was marked" in kept["declined"]["status"]

    erased = _run([_row(7, DRAWN)], [{"name": "accepted", "press": "a"}])
    assert erased["accepted"]["last"]["marked"] is True
    assert erased["accepted"]["last"]["mask"] == _row(7, EMPTY)["mask"]


def test_drawing_on_a_marked_row_saves_without_the_mark_and_the_body_has_no_control():
    marked = {"markable": True, "applied": True, "saved": None, "marked": True}
    out = _run([{**_row(7, EMPTY), "absent": marked}], [
        {"name": "open"},
        {"name": "drawn", "run": "mask[5]=1; save(false)"},
    ])
    assert "Marked absent on this row." in out["open"]["absentText"]
    assert out["drawn"]["last"]["marked"] is False and out["drawn"]["last"]["hasKey"] is False

    body = _run([{**_row(7, EMPTY), "absent": {"markable": False, "applied": False, "saved": None, "marked": False}}],
                [{"name": "open"}, {"name": "pressed", "press": "a"}], component="subject_body")
    assert body["open"]["absentHidden"] is True
    assert body["pressed"]["saves"] == 0 and "cannot be marked absent" in body["pressed"]["status"]
