"""Which marked rows of the 15-point layout are usable training rows.

Decided by the maintainer on 2026-12-24. For a row of ``head_tail11_v1`` in
a training store that has a point marked not visible:

1. ``swim_bladder`` (the centre of the swim-bladder mask) and ``tail_base``
   (the start of the tail, at the caudal end of the swim bladder on the
   body's centreline) must both be placed. Either one marked not visible
   makes the row not usable.
2. Any other point may be marked.
3. The placed points must span the merged export's box floor: the box the
   exporter computes from the placed points must be at least
   ``MIN_MARKED_ROW_BOX_SIDE_PX`` wide and high.
4. The two-placed-points rule of marked rows applies first.

Rows with every point placed, and runs of every other skeleton, are decided
as before. Every case goes through the real generator, the checkpoint Save
and Apply, and the stored run.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fisheye.labeling.web_keypoint_checkpoint_apply import apply_keypoint_checkpoints
from fisheye.labeling.web_keypoint_checkpoints import (
    keypoint_checkpoint_state,
    stage_keypoint_checkpoint,
)
from fisheye.shared.detect_reason_codec import read_reason_labels
from fisheye.shared.keypoint_origin import KEYPOINT_ORIGIN_CODES
from fisheye.shared.pose_schema import schema_from_package
from fisheye.shared.zarr.merged_keypoint_visibility import (
    MIN_MARKED_ROW_BOX_SIDE_PX,
    box_sides_px,
)
from fisheye.training.mask_tail_keypoints import (
    LEGACY_SCHEMA_NAME,
    NO_FINS_SCHEMA_NAME,
    SCHEMA_NAME,
    declared_layout,
    layout_holds_marked_rows_to_box_floor,
    layout_required_placed_points,
)
from fisheye.tune import keypoint_review_backend as editor
from fisheye.tune.keypoint_failure_review import (
    PLACED_POINTS_TOO_CLOSE_REASON,
    REQUIRED_POINT_NOT_PLACED_REASON,
    TOO_FEW_PLACED_POINTS_REASON,
)
from fisheye.utils import list_reviewed_keypoint_training_rows as listing
from fisheye.utils.export_keypoint_training_zarr import _pose_bbox_from_keypoints_px

from . import test_keypoint_not_visible_usable_rule as marked_rule
from .test_anchored_point_origin import _add_origin_arrays
from .test_keypoint_review_backend import _checkpoint_runtime
from .test_mask_tail_15_point_layout import (  # noqa: F401
    LABELS_15,
    SKELETON_15,
    _root,
    reviewable,
    scratch,
)

RUN = "head_tail11_edit_p15"
NOT_VISIBLE = KEYPOINT_ORIGIN_CODES["manual_not_visible"]
SWIM, EYE_LEFT, EYE_RIGHT, TAIL_BASE, TAIL_TIP, SNOUT = 0, 1, 2, 3, 13, 14
RULE_TAGS = {
    TOO_FEW_PLACED_POINTS_REASON,
    REQUIRED_POINT_NOT_PLACED_REASON,
    PLACED_POINTS_TOO_CLOSE_REASON,
}
REQUIRED_MESSAGE = (
    "This row was saved as not usable: {named} {verb} marked not visible. "
    "A row of this layout needs swim_bladder and tail_base placed to be used "
    "for training; any other point may be marked not visible. "
    "Place {named}, or leave the row not usable."
)
FLOOR_MESSAGE = (
    "This row was saved as not usable: its placed points are too close together. "
    "A row with a point marked not visible needs placed points whose box is at "
    "least 8 px wide and 8 px high to be used for training; this row's box is "
    "{width:.2f} x {height:.2f} px (the extent of the placed points plus half of it). "
    "Place the points further apart, or leave the row not usable."
)


class _Saver:
    """Save and Apply one row of the 15-point run the way the browser does."""

    def __init__(self, reviewable_fixture):
        self.path, _result, _full, self.store, runtimes = reviewable_fixture
        self.runtime = runtimes["p15"]
        self.applies = 0
        seed = _root(self.path)["keypoints_runs/head_tail11_seed_p15"]
        self.seed_points = np.asarray(seed["keypoints_roi"][:], dtype=np.float64)

    def save(self, row, points, marks=()):
        """Stage, Apply and read back: (stored row facts, the save's notice or None)."""
        session = self.runtime.review_session
        self.runtime.position = int(np.flatnonzero(np.asarray(session.failures) == row)[0])
        sent = [[float(x), float(y)] for x, y in np.asarray(points, dtype=np.float64)]
        for index in marks:
            sent[index] = [None, None]
        staged = stage_keypoint_checkpoint(
            self.store, self.runtime, user="alice", operation="replace_points",
            points=sent, not_visible=list(marks),
        )
        self.applies += 1
        apply_id = f"apply-{self.applies}"
        state = keypoint_checkpoint_state(self.store, self.runtime)
        applied = apply_keypoint_checkpoints(
            self.store, self.runtime, editor, apply_id=apply_id,
            checkpoint_snapshot_sha256=str(state["checkpoint_snapshot_sha256"]),
        )
        assert applied["applied_checkpoint_count"] == 1
        assert self.store.mark_session_checkpoint_apply_effects_complete(
            task_id=self.runtime.task_id, component_name="keypoints", apply_id=apply_id
        )
        return self.stored(row), staged.get("not_usable_notice")

    def stored(self, row):
        run = _root(self.path)[f"refined_keypoints_runs/{RUN}"]
        tags = str(read_reason_labels(run)[row]).split("|")
        return {
            "usable": bool(run["usable_keypoints"][row]),
            "eligible": bool(run["training_eligible"][row]),
            "tags": tags,
            "rule_tags": sorted(RULE_TAGS & set(tags)),
            "marked": np.flatnonzero(np.asarray(run["keypoint_origin"][row]) == NOT_VISIBLE).tolist(),
        }


@pytest.fixture
def saver(reviewable):  # noqa: F811
    return _Saver(reviewable)


def _box(points, marks, size=128):
    """The exporter's box of the placed points, width and height in crop pixels."""
    placed = np.ones(len(points), dtype=bool)
    placed[list(marks)] = False
    box = _pose_bbox_from_keypoints_px(
        np.asarray(points, dtype=np.float64)[None], roi_h=size, roi_w=size, placed=placed[None]
    )
    return box_sides_px(box, roi_h=size, roi_w=size)[0]


def _usable(facts):
    assert facts["usable"] and facts["eligible"], facts
    assert facts["rule_tags"] == [], facts


def _not_usable(facts, *tags):
    assert not facts["usable"] and not facts["eligible"], facts
    assert facts["rule_tags"] == sorted(tags), facts


# --- the layout's rules come from its table entry --------------------------------


def test_only_the_15_point_layout_has_marked_row_rules():
    assert layout_required_placed_points(NO_FINS_SCHEMA_NAME) == ("swim_bladder", "tail_base")
    assert layout_holds_marked_rows_to_box_floor(NO_FINS_SCHEMA_NAME) is True
    for name in (SCHEMA_NAME, LEGACY_SCHEMA_NAME, "traditional_v2", None):
        assert layout_required_placed_points(name) == ()
        assert layout_holds_marked_rows_to_box_floor(name) is False
    # The run's declared schema decides, not how many points it has.
    assert declared_layout({"pose_schema": {"name": NO_FINS_SCHEMA_NAME}}) == NO_FINS_SCHEMA_NAME
    assert declared_layout({"pose_schema": {"name": SCHEMA_NAME}}) == SCHEMA_NAME
    assert declared_layout({"pose_schema": {"name": "traditional_v2"}}) is None
    assert declared_layout({"keypoint_labels": LABELS_15, "kpt_shape": [15, 2]}) is None
    assert declared_layout({}) is None
    assert MIN_MARKED_ROW_BOX_SIDE_PX == 8.0


# --- the table of decisions, through Save and Apply ------------------------------


def test_which_marks_leave_a_15_point_row_usable(saver):
    base = saver.seed_points[0]
    assert np.isfinite(base).all()

    # Any point other than the two required ones may be marked.
    for marks in (
        [EYE_LEFT],
        [EYE_RIGHT],
        [SNOUT],
        [TAIL_TIP],
        list(range(4, 14)),  # Every tail station after the tail base.
        [EYE_LEFT, SNOUT, TAIL_TIP],
    ):
        facts, notice = saver.save(0, base, marks)
        _usable(facts)
        assert facts["marked"] == sorted(marks) and notice is None

    # The swim bladder and the tail base must be placed.
    # (With all three head points marked, this straight, upright fish also has
    # every placed point on its midline, so the row carries the floor's tag
    # too; the notice names the required point first.)
    only_required = (REQUIRED_POINT_NOT_PLACED_REASON,)
    both = (REQUIRED_POINT_NOT_PLACED_REASON, PLACED_POINTS_TOO_CLOSE_REASON)
    for marks, named, verb, tags in (
        ([SWIM], "swim_bladder", "is", only_required),
        ([TAIL_BASE], "tail_base", "is", only_required),
        ([SWIM, EYE_LEFT, EYE_RIGHT], "swim_bladder", "is", both),
        ([SWIM, TAIL_BASE], "swim_bladder and tail_base", "are", only_required),
        ([TAIL_BASE, SNOUT], "tail_base", "is", only_required),
    ):
        facts, notice = saver.save(0, base, marks)
        _not_usable(facts, *tags)
        assert facts["marked"] == sorted(marks)
        assert notice == {
            "reason": "required_point_not_placed",
            "message": REQUIRED_MESSAGE.format(named=named, verb=verb),
        }

    # A later save that places the point makes the row usable and drops the tag.
    facts, notice = saver.save(0, base, [SNOUT])
    _usable(facts)
    assert notice is None and "manual_correction" in facts["tags"]
    # A row with every point placed is decided as before, with nothing to say.
    facts, notice = saver.save(0, base)
    _usable(facts)
    assert facts["marked"] == [] and notice is None


def test_placed_points_must_span_the_box_floor(saver):
    base = saver.seed_points[0]
    everything_else = [i for i in range(15) if i not in (SWIM, TAIL_BASE)]

    # Only the two required points placed, one pixel apart.
    close = base.copy()
    close[SWIM], close[TAIL_BASE] = [60.5, 60.5], [61.5, 61.5]
    np.testing.assert_allclose(_box(close, everything_else), [1.5, 1.5])
    facts, notice = saver.save(0, close, everything_else)
    _not_usable(facts, PLACED_POINTS_TOO_CLOSE_REASON)
    assert notice == {
        "reason": "placed_points_too_close_together",
        "message": FLOOR_MESSAGE.format(width=1.5, height=1.5),
    }

    # The same two points far enough apart in both directions.
    apart = base.copy()
    apart[SWIM], apart[TAIL_BASE] = [60.5, 60.5], [66.5, 66.5]
    np.testing.assert_allclose(_box(apart, everything_else), [9.0, 9.0])
    facts, notice = saver.save(0, apart, everything_else)
    _usable(facts)
    assert notice is None

    # Wide enough but not high enough is still under the floor.
    level = base.copy()
    level[SWIM], level[TAIL_BASE] = [40.5, 60.5], [80.5, 61.5]
    facts, notice = saver.save(0, level, everything_else)
    _not_usable(facts, PLACED_POINTS_TOO_CLOSE_REASON)
    assert notice["message"] == FLOOR_MESSAGE.format(width=60.0, height=1.5)

    # The floor itself: a box exactly 8.0 px wide is usable, 7.99 px is not.
    # The eye is marked; every placed point sits at x = 0 except the tail tip.
    def squeezed(span):
        points = base.copy()
        points[:, 0] = 0.0
        points[TAIL_TIP, 0] = span
        return points

    exact = squeezed(float(np.float32(16.0 / 3.0)))
    width, height = _box(exact, [EYE_LEFT])
    assert width == MIN_MARKED_ROW_BOX_SIDE_PX == 8.0 and height > 8.0
    facts, notice = saver.save(0, exact, [EYE_LEFT])
    _usable(facts)
    assert notice is None

    under = squeezed(7.99 / 1.5)
    width, height = _box(under, [EYE_LEFT])
    assert 7.989 < width < 7.991
    facts, notice = saver.save(0, under, [EYE_LEFT])
    _not_usable(facts, PLACED_POINTS_TOO_CLOSE_REASON)
    assert notice == {
        "reason": "placed_points_too_close_together",
        "message": FLOOR_MESSAGE.format(width=width, height=height),
    }
    assert "this row's box is 7.99 x " in notice["message"]

    # With every point placed the same squeezed row is not held to the floor,
    # as before; the head triangle decides it.
    facts, notice = saver.save(0, under)
    assert notice is None and facts["rule_tags"] == []

    # A consequence of measuring the placed points: this fixture's fish is
    # straight and upright, so with both eyes marked every placed point lies
    # on its midline and the box has no width.
    width, height = _box(base, [EYE_LEFT, EYE_RIGHT])
    assert width < 1.0 and height > 8.0
    facts, notice = saver.save(0, base, [EYE_LEFT, EYE_RIGHT])
    _not_usable(facts, PLACED_POINTS_TOO_CLOSE_REASON)
    assert notice["reason"] == "placed_points_too_close_together"


def test_two_placed_points_rule_comes_first(saver):
    base = saver.seed_points[0]
    # Only the swim bladder placed: fewer than two placed points.
    marks = [i for i in range(15) if i != SWIM]
    facts, notice = saver.save(0, base, marks)
    _not_usable(facts, TOO_FEW_PLACED_POINTS_REASON, REQUIRED_POINT_NOT_PLACED_REASON)
    assert notice == {
        "reason": "fewer_than_two_placed_points",
        "message": editor.TOO_FEW_PLACED_POINTS_MESSAGE,
    }
    # Two placed points that are not the required pair: the required-point rule answers.
    marks = [i for i in range(15) if i not in (EYE_LEFT, TAIL_TIP)]
    facts, notice = saver.save(0, base, marks)
    _not_usable(facts, REQUIRED_POINT_NOT_PLACED_REASON)
    assert notice["reason"] == "required_point_not_placed"
    assert notice["message"] == REQUIRED_MESSAGE.format(
        named="swim_bladder and tail_base", verb="are"
    )
    # A required point marked and the rest squeezed together: both tags, the
    # required point named first.
    close = base.copy()
    close[:, 0] = 60.5
    close[:, 1] = np.linspace(60.5, 62.5, 15)
    facts, notice = saver.save(0, close, [TAIL_BASE])
    _not_usable(facts, REQUIRED_POINT_NOT_PLACED_REASON, PLACED_POINTS_TOO_CLOSE_REASON)
    assert notice["reason"] == "required_point_not_placed"


def test_backend_save_gives_the_same_answers_as_the_checkpoint_path(reviewable):  # noqa: F811
    path = reviewable[0]
    session = editor.resolve_review_session(str(path), refined_run=RUN, include_all=True)
    points = np.asarray(session.kp_roi_arr[2], dtype=np.float64)
    result = editor.save_roi_correction(session, position=2, points=points, not_visible=[SWIM])
    assert result["not_usable_notice"]["reason"] == "required_point_not_placed"
    assert result["readback"]["status"]["usable_keypoints"] is False
    assert not bool(session.refined["training_eligible"][2])
    result = editor.save_roi_correction(session, position=2, points=points, not_visible=[EYE_LEFT])
    assert "not_usable_notice" not in result
    assert result["readback"]["status"]["usable_keypoints"] is True
    assert bool(session.refined["training_eligible"][2])


def test_listing_takes_only_the_usable_rows(saver, tmp_path):
    base = saver.seed_points
    # Row 0: swim bladder marked (not usable). Row 2: an eye marked (usable).
    # Row 1 was never saved.
    facts, _ = saver.save(0, base[0], [SWIM])
    _not_usable(facts, REQUIRED_POINT_NOT_PLACED_REASON)
    facts, _ = saver.save(2, base[2], [EYE_LEFT])
    _usable(facts)
    session = editor.resolve_review_session(str(saver.path), refined_run=RUN, include_all=True)
    editor.apply_review_status(
        session, state="approved", method="manual", intended_use="training", reviewer="alice"
    )

    def listed(name):
        out = tmp_path / name
        assert listing.main(
            ["--skeleton-id", SKELETON_15, "--zarr", str(saver.path), "--out-dir", str(out)]
        ) == 0
        manifest = json.loads((out / "selection.json").read_text())
        assert [run["refined_run"] for run in manifest["runs"]] == [RUN]
        return pd.read_parquet(out / "rows.parquet"), pd.read_parquet(out / "points.parquet")

    rows, points = listed("first")
    assert rows["row_index"].tolist() == [2]
    hidden = points[points["origin"] == "manual_not_visible"]
    assert list(zip(hidden["row_index"], hidden["bodypart"])) == [(2, "eye_left")]
    # Placing the swim bladder makes row 0 usable. The edit came after the
    # approval, so the review is open again; once the run is approved again
    # the listing takes the row.
    facts, notice = saver.save(0, base[0], [SNOUT])
    _usable(facts)
    assert notice is None
    session = editor.resolve_review_session(str(saver.path), refined_run=RUN, include_all=True)
    status = dict(session.refined.attrs["keypoint_review_status"])
    assert (status["state"], status["method"]) == ("needs_review", "reopened_by_keypoint_edit")
    editor.apply_review_status(
        session, state="approved", method="manual", intended_use="training", reviewer="alice"
    )
    rows, points = listed("second")
    assert rows["row_index"].tolist() == [0, 2]


# --- every other skeleton keeps the earlier rule ---------------------------------


def _other_run(tmp_path, keypoint_count, *, labels=None, schema=None, points=None,
               archive_name=marked_rule.TRAINING_STORE):
    """A run of another skeleton that takes marks (the earlier rule's fixture); a training store by default."""
    store, runtime = _checkpoint_runtime(
        tmp_path, keypoint_count=keypoint_count, archive_name=archive_name
    )
    session = runtime.review_session
    _add_origin_arrays(session.refined, 4, keypoint_count, codes=marked_rule.CODES)
    session.records_point_origin = True
    if labels is not None:
        session.keypoint_labels = list(labels)
    if schema is not None:
        session.refined.attrs["pose_schema"] = {"name": schema}
    if points is not None:
        session.kp_roi_arr[0] = np.asarray(points, dtype=np.float64)
    return store, runtime


def _saved_other(tmp_path, keypoint_count, marks, points, **kwargs):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store, runtime = _other_run(tmp_path, keypoint_count, points=points, **kwargs)
    try:
        sent = [list(map(float, point)) for point in points]
        for index in marks:
            sent[index] = [None, None]
        staged = stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=sent, not_visible=list(marks),
        )
        marked_rule._apply(store, runtime, "apply")
        session = runtime.review_session
        return (
            bool(session.refined["usable_keypoints"][0]),
            str(session.refined["reason"][0]),
            staged.get("not_usable_notice"),
        )
    finally:
        store.close()


def _small_points(count):
    """The fixture's passing head triangle, then points spread over its 16 x 12 px crop."""
    rest = [[3.0 + 0.5 * i, 1.0 + 0.6 * i] for i in range(count - 3)]
    return [list(point) for point in marked_rule.POINTS[:3]] + rest


@pytest.mark.parametrize(
    "case",
    [
        "five_point",
        "nineteen_point_declared",
        "fifteen_labels_without_the_declared_schema",
    ],
)
def test_other_skeletons_keep_the_earlier_rule(tmp_path, case):
    if case == "five_point":
        count, kwargs = 5, {}
    elif case == "nineteen_point_declared":
        count = 19
        kwargs = {"labels": schema_from_package(SCHEMA_NAME).node_names, "schema": SCHEMA_NAME}
    else:
        count, kwargs = 15, {"labels": LABELS_15}
    points = marked_rule.POINTS if count == 5 else _small_points(count)
    others = [i for i in range(count) if i not in (0, 3)]
    close = [list(point) for point in points]
    close[0], close[3] = [5.0, 5.0], [6.0, 6.0]
    for name, marks, sent in (
        ("swim bladder marked", [0], points),
        ("index 3 marked", [3], points),
        ("all three head points marked", [0, 1, 2], points),
        ("two placed points one pixel apart", others, close),
    ):
        usable, reason, notice = _saved_other(tmp_path / name.replace(" ", "_"), count, marks, sent, **kwargs)
        assert usable is True, (case, name)
        assert notice is None, (case, name)
        assert not RULE_TAGS & set(reason.split("|")), (case, name, reason)
    # One placed point is the earlier rule's own refusal, unchanged.
    usable, reason, notice = _saved_other(
        tmp_path / "one", count, [i for i in range(count) if i != 3], points, **kwargs
    )
    assert usable is False
    assert reason == "manual_correction|fewer_than_two_placed_points"
    assert notice == {
        "reason": "fewer_than_two_placed_points",
        "message": editor.TOO_FEW_PLACED_POINTS_MESSAGE,
    }


def test_the_same_run_declared_as_the_15_point_layout_follows_its_rules(tmp_path):
    """The contrast to the test above: only the declared schema differs."""

    kwargs = {"labels": LABELS_15, "schema": NO_FINS_SCHEMA_NAME}
    points = _small_points(15)
    usable, reason, notice = _saved_other(tmp_path / "swim", 15, [0], points, **kwargs)
    assert usable is False and notice["reason"] == "required_point_not_placed"
    assert reason.split("|")[-1] == "required_point_not_placed"
    usable, reason, notice = _saved_other(tmp_path / "eye", 15, [1], points, **kwargs)
    # Without the eye the placed points span 6.5 x 6.6 px: a box of 9.75 x 9.9 px.
    assert usable is True and notice is None
    others = [i for i in range(15) if i not in (0, 3)]
    close = [list(point) for point in points]
    close[0], close[3] = [5.0, 5.0], [6.0, 6.0]
    usable, reason, notice = _saved_other(tmp_path / "close", 15, others, close, **kwargs)
    assert usable is False and notice["reason"] == "placed_points_too_close_together"


def test_the_15_point_rules_do_not_apply_outside_a_training_store(tmp_path):
    """The same declared 15-point run in a store that is not a training store.

    The marked-row rules of the layout decide usable training rows. In any
    other store a save is decided as it was before them: the two new reasons
    are never given, whichever points are marked.
    """

    kwargs = {"labels": LABELS_15, "schema": NO_FINS_SCHEMA_NAME,
              "archive_name": marked_rule.ANALYSIS_STORE}
    points = _small_points(15)
    others = [i for i in range(15) if i not in (0, 3)]
    close = [list(point) for point in points]
    close[0], close[3] = [5.0, 5.0], [6.0, 6.0]
    for name, marks, sent in (
        ("swim bladder marked", [0], points),
        ("tail base marked", [3], points),
        ("two placed points one pixel apart", others, close),
    ):
        analysis = _saved_other(tmp_path / ("a_" + name.replace(" ", "_")), 15, marks, sent, **kwargs)
        usable, reason, notice = analysis
        assert not RULE_TAGS & set(reason.split("|")), (name, reason)
        assert notice is None or notice["reason"] not in RULE_TAGS, (name, notice)
        # The same save without the declared layout gives the same answer in this store.
        plain = _saved_other(
            tmp_path / ("p_" + name.replace(" ", "_")), 15, marks, sent,
            labels=LABELS_15, archive_name=marked_rule.ANALYSIS_STORE,
        )
        assert analysis == plain, name
    # The contrast: in a training store the first of these saves is not usable.
    usable, reason, notice = _saved_other(
        tmp_path / "training", 15, [0], points, labels=LABELS_15, schema=NO_FINS_SCHEMA_NAME
    )
    assert usable is False and notice["reason"] == "required_point_not_placed"


def test_the_task_notes_say_what_to_do_when_the_tail_base_is_outside_the_crop():
    """Both generators of 15-point tasks tell the labeler the one case the rule leaves open."""

    import inspect

    from fisheye.training import native_mask_tail_review, recover_merged_subject_masks

    sentence = (
        "If the tail base is outside the crop, the row cannot be used: mark the tail points "
        "not visible with V and go on to the next crop."
    )
    for module in (native_mask_tail_review, recover_merged_subject_masks):
        source = inspect.getsource(module)
        assert source.count(sentence) == 1, module.__name__
        assert (
            "The swim bladder and the tail base must be placed for a row to be usable. " + sentence
        ) in source, module.__name__
