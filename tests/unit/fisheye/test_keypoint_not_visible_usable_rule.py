"""Whether a saved row with a point marked not visible is usable.

The head triangle is swim bladder, left eye, right eye. A saved row is usable
when its placed points pass the confidence check and the head triangle passes
its angle and area limits.

In a training store (``*_training.zarr``), a row where a person marked a
head-triangle point not visible has no triangle to check. The check does not
apply to that row, so it does not make the row unusable: the row is usable
when at least two points are placed and the placed points pass the confidence
check. ``geometry_valid`` stays false and the triangle metrics stay NaN,
because no triangle was checked.

Two placed points are needed because the merged export computes such a row's
box from its placed points. With fewer the row is saved not usable, its reason
gains ``fewer_than_two_placed_points``, and the save result says so in words
(``not_usable_notice``).

Everything else is stored exactly as before: rows without a mark in every
store, and marked rows outside a training store. The expected arrays below
were recorded from the code before the rule was added.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fisheye.labeling.web_keypoint_checkpoints import stage_keypoint_checkpoint
from fisheye.shared.keypoint_origin import (
    MANUAL,
    MANUAL_CODE,
    MANUAL_NOT_VISIBLE,
    MANUAL_NOT_VISIBLE_CODE,
    MISSING,
    MODEL_PREDICTION,
    MODEL_PREDICTION_CODE,
    keypoint_origin_codebook,
)

from .test_anchored_point_origin import _add_origin_arrays, _apply
from .test_keypoint_review_backend import _checkpoint_runtime

CODES = keypoint_origin_codebook(MISSING, MANUAL, MODEL_PREDICTION, MANUAL_NOT_VISIBLE)
ANALYSIS_STORE = "review.zarr"
TRAINING_STORE = "rec_training.zarr"
STORES = (ANALYSIS_STORE, TRAINING_STORE)

# swim_bladder, eye_left, eye_right (the head triangle), snout_tip, tail_tip.
POINTS = [[2.0, 2.0], [5.0, 3.0], [3.0, 7.0], [4.0, 9.0], [8.0, 1.0]]
EYE_RIGHT = 2
TAIL_TIP = 4
NAN = float("nan")
HEADING = -56.309932474020215
TRIANGLE_ANGLES = [37.8749836510982, 81.869897645844, 60.25511870305778]
SEED, HIDDEN = MODEL_PREDICTION_CODE, MANUAL_NOT_VISIBLE_CODE

# Row 0 as stored before the rule was added, for a row with every point placed
# whose head triangle passes.
PLACED_ROW = {
    "confidence": 1.0,
    "confidence_valid": True,
    "detection_source": 0,
    "edit_applied": True,
    "flip_corrected": False,
    "geometry_valid": True,
    "heading": HEADING,
    "heading_finite": True,
    "heading_usable": True,
    "keypoint_confidences": [1.0, 1.0, 1.0, 1.0, 1.0],
    "keypoint_manual_edit": [False, False, False, False, False],
    "keypoint_origin": [SEED, SEED, SEED, SEED, SEED],
    "keypoints_img": [[2.0, 3.0], [7.0, 6.0], [7.0, 12.0], [10.0, 16.0], [16.0, 10.0]],
    "keypoints_norm": [
        [0.125, 0.25],
        [0.4375, 0.5],
        [0.4375, 1.0],
        [0.625, 1.3333333333333333],
        [1.0, 0.8333333333333334],
    ],
    "keypoints_roi": POINTS,
    "min_angle": 37.8749836510982,
    "quality_labels": 0,
    "reason": "manual_correction",
    "refined_success": True,
    "triangle_angles": TRIANGLE_ANGLES,
    "triangle_area": 7.0,
    "usable_keypoints": True,
}
# The same row when the head triangle fails its area limit.
TRIANGLE_FAILS = {
    "geometry_valid": False,
    "reason": "manual_correction|geometry_issue",
    "usable_keypoints": False,
}
# The same row with the tail tip marked not visible.
TAIL_TIP_HIDDEN = {
    "keypoint_confidences": [1.0, 1.0, 1.0, 1.0, NAN],
    "keypoint_manual_edit": [False, False, False, False, True],
    "keypoint_origin": [SEED, SEED, SEED, SEED, HIDDEN],
    "keypoints_img": [[2.0, 3.0], [7.0, 6.0], [7.0, 12.0], [10.0, 16.0], [NAN, NAN]],
    "keypoints_norm": [
        [0.125, 0.25],
        [0.4375, 0.5],
        [0.4375, 1.0],
        [0.625, 1.3333333333333333],
        [NAN, NAN],
    ],
    "keypoints_roi": [[2.0, 2.0], [5.0, 3.0], [3.0, 7.0], [4.0, 9.0], [NAN, NAN]],
}
# The same row with the right eye marked not visible, outside a training store.
EYE_RIGHT_HIDDEN = {
    "geometry_valid": False,
    "heading": NAN,
    "heading_finite": False,
    "heading_usable": False,
    "keypoint_confidences": [1.0, 1.0, NAN, 1.0, 1.0],
    "keypoint_manual_edit": [False, False, True, False, False],
    "keypoint_origin": [SEED, SEED, HIDDEN, SEED, SEED],
    "keypoints_img": [[2.0, 3.0], [7.0, 6.0], [NAN, NAN], [10.0, 16.0], [16.0, 10.0]],
    "keypoints_norm": [
        [0.125, 0.25],
        [0.4375, 0.5],
        [NAN, NAN],
        [0.625, 1.3333333333333333],
        [1.0, 0.8333333333333334],
    ],
    "keypoints_roi": [[2.0, 2.0], [5.0, 3.0], [NAN, NAN], [4.0, 9.0], [8.0, 1.0]],
    "min_angle": NAN,
    "reason": "manual_correction|geometry_issue",
    "triangle_angles": [NAN, NAN, NAN],
    "triangle_area": NAN,
    "usable_keypoints": False,
}
# The same row with every point marked not visible.
EVERY_POINT_HIDDEN = {
    "geometry_valid": False,
    "heading": NAN,
    "heading_finite": False,
    "heading_usable": False,
    "keypoint_confidences": [NAN] * 5,
    "keypoint_manual_edit": [True] * 5,
    "keypoint_origin": [HIDDEN] * 5,
    "keypoints_img": [[NAN, NAN]] * 5,
    "keypoints_norm": [[NAN, NAN]] * 5,
    "keypoints_roi": [[NAN, NAN]] * 5,
    "min_angle": NAN,
    "reason": "manual_correction|geometry_issue",
    "triangle_angles": [NAN, NAN, NAN],
    "triangle_area": NAN,
    "usable_keypoints": False,
}


def _runtime(tmp_path: Path, store_name: str, *, keypoint_count: int = 5):
    """Row 0 is a model seed with every point placed, in a store named ``store_name``."""

    store, runtime = _checkpoint_runtime(
        tmp_path, keypoint_count=keypoint_count, archive_name=store_name
    )
    session = runtime.review_session
    _add_origin_arrays(session.refined, 4, keypoint_count, codes=CODES)
    session.records_point_origin = True
    session.refined.attrs["heading_computation"] = {
        "direction_from": {"op": "keypoint", "label": "swim_bladder"},
        "direction_to": {"op": "midpoint", "labels": ["eye_left", "eye_right"]},
    }
    session.kp_roi_arr[0] = np.asarray(POINTS[:keypoint_count], dtype=np.float64)
    return store, runtime


def _save_and_apply(store, runtime, *, marks=(), points=POINTS, apply_id="apply"):
    """Save row 0 the way the browser does (null for a marked point), then Apply."""

    sent = [list(point) for point in points]
    for index in marks:
        sent[index] = [None, None]
    stage_keypoint_checkpoint(
        store, runtime, user="alice", operation="replace_points",
        points=sent, not_visible=list(marks),
    )
    result = _apply(store, runtime, apply_id)
    assert result["applied_checkpoint_count"] == 1


def _stored_row(session, row: int = 0) -> dict[str, object]:
    """Every array of the run, at ``row``."""

    return {
        name: np.asarray(session.refined[name][row]).tolist()
        for name in sorted(session.refined)
    }


def _assert_row(session, expected: dict[str, object]) -> None:
    stored = _stored_row(session)
    assert sorted(stored) == sorted(expected)
    for name, value in expected.items():
        np.testing.assert_array_equal(
            np.asarray(stored[name], dtype=object if name == "reason" else None),
            np.asarray(value, dtype=object if name == "reason" else None),
            err_msg=name,
        )


def _saved_row(tmp_path, store_name, *, marks=(), prepare=None, keypoint_count=5):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store, runtime = _runtime(tmp_path, store_name, keypoint_count=keypoint_count)
    try:
        if prepare is not None:
            prepare(runtime.review_session)
        _save_and_apply(
            store, runtime, marks=marks, points=POINTS[:keypoint_count]
        )
        return runtime.review_session
    finally:
        store.close()


def _tight_triangle_limit(session) -> None:
    session.min_triangle_area = 1000.0


def _unreachable_confidence(session) -> None:
    session.confidence_threshold = 2.0


def _differing_arrays(first: dict[str, object], second: dict[str, object]) -> set[str]:
    assert sorted(first) == sorted(second)
    return {
        name
        for name in first
        if not np.array_equal(
            np.asarray(first[name], dtype=object if name == "reason" else None),
            np.asarray(second[name], dtype=object if name == "reason" else None),
            equal_nan=name != "reason",
        )
    }


# --- preserved: rows without a mark, in every store -----------------------------


@pytest.mark.parametrize("store_name", STORES)
def test_row_without_a_mark_is_stored_as_before(tmp_path, store_name):
    session = _saved_row(tmp_path, store_name)
    _assert_row(session, PLACED_ROW)


@pytest.mark.parametrize("store_name", STORES)
def test_row_without_a_mark_whose_triangle_fails_is_stored_as_before(
    tmp_path, store_name
):
    session = _saved_row(tmp_path, store_name, prepare=_tight_triangle_limit)
    _assert_row(session, {**PLACED_ROW, **TRIANGLE_FAILS})


# --- preserved: marked rows outside a training store ----------------------------


def test_hidden_tail_tip_outside_a_training_store_is_stored_as_before(tmp_path):
    session = _saved_row(tmp_path, ANALYSIS_STORE, marks=[TAIL_TIP])
    _assert_row(session, {**PLACED_ROW, **TAIL_TIP_HIDDEN})


def test_hidden_eye_outside_a_training_store_is_stored_as_before(tmp_path):
    session = _saved_row(tmp_path, ANALYSIS_STORE, marks=[EYE_RIGHT])
    _assert_row(session, {**PLACED_ROW, **EYE_RIGHT_HIDDEN})


def test_every_point_hidden_outside_a_training_store_is_stored_as_before(tmp_path):
    session = _saved_row(tmp_path, ANALYSIS_STORE, marks=[0, 1, 2, 3, 4])
    _assert_row(session, {**PLACED_ROW, **EVERY_POINT_HIDDEN})


# --- the rule: a hidden head point in a training store --------------------------


def test_hidden_eye_in_a_training_store_is_usable(tmp_path):
    session = _saved_row(tmp_path, TRAINING_STORE, marks=[EYE_RIGHT])
    # No triangle was checked, so nothing claims one: only usable_keypoints and
    # the geometry_issue reason differ from the row outside a training store.
    _assert_row(
        session,
        {
            **PLACED_ROW,
            **EYE_RIGHT_HIDDEN,
            "usable_keypoints": True,
            "reason": "manual_correction",
        },
    )
    assert session.refined["geometry_valid"][0] == np.False_
    assert np.isnan(session.refined["triangle_area"][0])
    assert np.isnan(session.refined["heading"][0])
    assert session.refined["heading_usable"][0] == np.False_


@pytest.mark.parametrize("marks", [[0], [1], [2], [1, 2], [0, 1, 2], [2, 4]])
def test_any_hidden_head_point_in_a_training_store_is_usable(tmp_path, marks):
    training = _stored_row(_saved_row(tmp_path / "t", TRAINING_STORE, marks=marks))
    analysis = _stored_row(_saved_row(tmp_path / "a", ANALYSIS_STORE, marks=marks))
    assert training["usable_keypoints"] is True
    assert analysis["usable_keypoints"] is False
    assert training["geometry_valid"] is False
    assert _differing_arrays(training, analysis) == {"usable_keypoints", "reason"}


def test_store_marked_training_by_its_root_attribute_follows_the_rule(tmp_path):
    def mark_training(session) -> None:
        session.root.attrs["zarr_purpose"] = "training"

    session = _saved_row(
        tmp_path, ANALYSIS_STORE, marks=[EYE_RIGHT], prepare=mark_training
    )
    assert session.refined["usable_keypoints"][0] == np.True_
    assert session.refined["geometry_valid"][0] == np.False_


def test_three_point_run_with_a_hidden_point_in_a_training_store_is_usable(tmp_path):
    session = _saved_row(tmp_path, TRAINING_STORE, marks=[2], keypoint_count=3)
    assert session.refined["usable_keypoints"][0] == np.True_
    assert session.refined["geometry_valid"][0] == np.False_
    assert np.isnan(np.asarray(session.kp_roi_arr[0])[2]).all()


# --- unchanged in a training store ----------------------------------------------


def test_hidden_tail_tip_in_a_training_store_is_usable_as_before(tmp_path):
    session = _saved_row(tmp_path, TRAINING_STORE, marks=[TAIL_TIP])
    _assert_row(session, {**PLACED_ROW, **TAIL_TIP_HIDDEN})


def test_placed_head_triangle_that_fails_is_not_usable_in_a_training_store(tmp_path):
    session = _saved_row(
        tmp_path, TRAINING_STORE, marks=[TAIL_TIP], prepare=_tight_triangle_limit
    )
    # All three head points are placed, so the triangle check applies.
    _assert_row(session, {**PLACED_ROW, **TAIL_TIP_HIDDEN, **TRIANGLE_FAILS})


def test_every_point_hidden_in_a_training_store_is_not_usable(tmp_path):
    session = _saved_row(tmp_path, TRAINING_STORE, marks=[0, 1, 2, 3, 4])
    # Nothing is placed, so there is nothing to train on. No triangle was
    # checked, so the row carries no geometry_issue reason; its reason says
    # that too few points are placed.
    _assert_row(
        session,
        {
            **PLACED_ROW,
            **EVERY_POINT_HIDDEN,
            "reason": "manual_correction|fewer_than_two_placed_points",
        },
    )


# --- the rule needs two placed points ---------------------------------------------


def test_one_placed_point_in_a_training_store_is_not_usable(tmp_path):
    marks = [0, 1, 2, 3]
    training = _stored_row(_saved_row(tmp_path / "t", TRAINING_STORE, marks=marks))
    analysis = _stored_row(_saved_row(tmp_path / "a", ANALYSIS_STORE, marks=marks))
    assert training["usable_keypoints"] is False
    assert training["confidence_valid"] is True
    assert training["reason"] == "manual_correction|fewer_than_two_placed_points"
    # Outside a training store the row is not usable for its missing triangle,
    # as before; only the reason differs.
    assert analysis["usable_keypoints"] is False
    assert analysis["reason"] == "manual_correction|geometry_issue"
    assert _differing_arrays(training, analysis) == {"reason"}


def test_two_placed_points_in_a_training_store_are_enough(tmp_path):
    training = _stored_row(_saved_row(tmp_path, TRAINING_STORE, marks=[0, 1, 2]))
    assert training["usable_keypoints"] is True
    assert training["reason"] == "manual_correction"


def test_three_point_run_with_two_hidden_points_is_not_usable(tmp_path):
    session = _saved_row(tmp_path, TRAINING_STORE, marks=[1, 2], keypoint_count=3)
    assert session.refined["usable_keypoints"][0] == np.False_
    assert session.refined["geometry_valid"][0] == np.False_
    assert session.refined["reason"][0] == "manual_correction|fewer_than_two_placed_points"


def test_the_backend_save_result_says_why_the_row_is_not_usable(tmp_path):
    from fisheye.tune import keypoint_review_backend as backend

    store, runtime = _runtime(tmp_path, TRAINING_STORE, keypoint_count=3)
    try:
        session = runtime.review_session
        points = [list(point) for point in POINTS[:3]]
        result = backend.save_roi_correction(
            session, position=0, points=points, not_visible=[1, 2]
        )
        assert result["not_usable_notice"] == {
            "reason": "fewer_than_two_placed_points",
            "message": (
                "This row was saved as not usable: fewer than two points are placed. "
                "A row with a point marked not visible needs at least two placed points "
                "to be used for training. Place another point, or leave the row not usable."
            ),
        }
        assert (
            result["readback"]["reason"]
            == "manual_correction|fewer_than_two_placed_points"
        )
        assert result["readback"]["status"]["usable_keypoints"] is False
        # One hidden point leaves two placed: usable, and nothing to say.
        result = backend.save_roi_correction(
            session, position=0, points=points, not_visible=[2]
        )
        assert "not_usable_notice" not in result
        assert result["readback"]["reason"] == "manual_correction"
        assert result["readback"]["status"]["usable_keypoints"] is True
    finally:
        store.close()


def test_placing_a_point_later_drops_the_reason(tmp_path):
    store, runtime = _runtime(tmp_path, TRAINING_STORE, keypoint_count=3)
    try:
        session = runtime.review_session
        _save_and_apply(
            store, runtime, marks=[1, 2], points=POINTS[:3], apply_id="apply-one"
        )
        assert session.refined["usable_keypoints"][0] == np.False_
        assert store.mark_session_checkpoint_apply_effects_complete(
            task_id="task-a", component_name="keypoints", apply_id="apply-one"
        )
        _save_and_apply(
            store, runtime, marks=[2], points=POINTS[:3], apply_id="apply-two"
        )
        assert session.refined["usable_keypoints"][0] == np.True_
        assert session.refined["reason"][0] == "manual_correction"
    finally:
        store.close()


def test_hidden_eye_with_a_failed_confidence_check_is_not_usable(tmp_path):
    session = _saved_row(
        tmp_path, TRAINING_STORE, marks=[EYE_RIGHT], prepare=_unreachable_confidence
    )
    assert session.refined["confidence_valid"][0] == np.False_
    assert session.refined["usable_keypoints"][0] == np.False_


def test_placing_the_hidden_eye_later_brings_the_triangle_check_back(tmp_path):
    store, runtime = _runtime(tmp_path, TRAINING_STORE)
    try:
        session = runtime.review_session
        _save_and_apply(store, runtime, marks=[EYE_RIGHT], apply_id="apply-mark")
        assert session.refined["usable_keypoints"][0] == np.True_
        assert store.mark_session_checkpoint_apply_effects_complete(
            task_id="task-a", component_name="keypoints", apply_id="apply-mark"
        )
        session.min_triangle_area = 1000.0
        _save_and_apply(store, runtime, apply_id="apply-place")
        assert session.refined["keypoint_origin"][0][EYE_RIGHT] == MANUAL_CODE
        assert session.refined["geometry_valid"][0] == np.False_
        assert session.refined["usable_keypoints"][0] == np.False_
        assert session.refined["reason"][0] == "manual_correction|geometry_issue"
    finally:
        store.close()


# --- the browser's HTTP Save and Apply -------------------------------------------


@pytest.mark.parametrize(
    ("store_name", "usable"), [(TRAINING_STORE, True), (ANALYSIS_STORE, False)]
)
def test_http_save_and_apply_of_a_hidden_eye(tmp_path, store_name, usable):
    from .test_labeling_web_routes import _json_request, _running_server

    store, runtime = _runtime(tmp_path, store_name)
    try:
        session = runtime.review_session

        def configure(state):
            state.keypoint_sessions[runtime.session_id] = runtime

        base = f"/api/sessions/{runtime.session_id}/keypoints"
        with _running_server(store, user="alice", configure_state=configure) as url:
            _status, initial = _json_request(url, f"{base}/state")
            token = initial["state"]["target_token"]
            _status, current = _json_request(url, f"{base}/roi/current")
            roi = current.get("roi", current)
            save_status, saved = _json_request(
                url, f"{base}/save", method="POST",
                payload={
                    "points": roi["points"],
                    "not_visible": [EYE_RIGHT],
                    "target_token": token,
                },
            )
            apply_status, applied = _json_request(
                url, f"{base}/apply", method="POST",
                payload={
                    "apply_id": "http-hidden-eye",
                    "checkpoint_snapshot_sha256": saved["state"]["checkpoint_snapshot_sha256"],
                    "target_token": token,
                },
            )

        assert save_status == 200, saved
        assert saved["roi"]["not_visible"] == [EYE_RIGHT]
        assert apply_status == 200, applied
        assert applied["result"]["applied_checkpoint_count"] == 1
        assert np.isnan(np.asarray(session.kp_roi_arr[0])[EYE_RIGHT]).all()
        assert bool(session.refined["usable_keypoints"][0]) is usable
        assert session.refined["geometry_valid"][0] == np.False_
        assert np.isnan(session.refined["triangle_area"][0])
        # Two points stay placed: the save has nothing to say about usability.
        assert "not_usable_notice" not in saved["result"]
    finally:
        store.close()


def test_http_save_of_a_row_with_one_placed_point_says_it_is_not_usable(tmp_path):
    from .test_labeling_web_routes import _json_request, _running_server

    store, runtime = _runtime(tmp_path, TRAINING_STORE, keypoint_count=3)
    try:
        session = runtime.review_session

        def configure(state):
            state.keypoint_sessions[runtime.session_id] = runtime

        base = f"/api/sessions/{runtime.session_id}/keypoints"
        with _running_server(store, user="alice", configure_state=configure) as url:
            _status, initial = _json_request(url, f"{base}/state")
            token = initial["state"]["target_token"]
            _status, current = _json_request(url, f"{base}/roi/current")
            roi = current.get("roi", current)
            save_status, saved = _json_request(
                url, f"{base}/save", method="POST",
                payload={
                    "points": roi["points"],
                    "not_visible": [1, 2],
                    "target_token": token,
                    "advance": False,
                },
            )
            apply_status, applied = _json_request(
                url, f"{base}/apply", method="POST",
                payload={
                    "apply_id": "http-one-placed",
                    "checkpoint_snapshot_sha256": saved["state"]["checkpoint_snapshot_sha256"],
                    "target_token": token,
                },
            )
            _status, after = _json_request(url, f"{base}/roi/current")

        # The Save response says it, before anything is applied.
        assert save_status == 200, saved
        assert saved["result"]["applied"] is False
        assert saved["result"]["not_usable_notice"]["reason"] == "fewer_than_two_placed_points"
        assert saved["result"]["not_usable_notice"]["message"].startswith(
            "This row was saved as not usable: fewer than two points are placed."
        )
        # Apply writes the row as saved; the editor's Reason line then shows the tag.
        assert apply_status == 200, applied
        assert session.refined["usable_keypoints"][0] == np.False_
        after_roi = after.get("roi", after)
        assert after_roi["reason"] == "manual_correction|fewer_than_two_placed_points"
        assert after_roi["status"]["usable_keypoints"] is False
    finally:
        store.close()
