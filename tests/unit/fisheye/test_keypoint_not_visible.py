"""A person can mark a keypoint not visible, so a row with a missing point saves.

A seeded candidate row (for example a TailCycleNet prediction whose point fell
outside the crop) holds NaN for that point, and Save refuses an incomplete row.
On a run that records per-point origin and declares ``manual_not_visible`` in
its ``keypoint_origin_codes``, the labeler marks the point not visible: it is
stored as NaN with origin ``manual_not_visible`` and ``keypoint_manual_edit``
set, through the real checkpoint and Apply path. Runs that do not declare the
code (recovered and native runs, which bind their codebook into a contract
digest) refuse the mark, and their codebook is never extended on first use.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fisheye.labeling.web_keypoint_checkpoints import (
    KEYPOINT_CHECKPOINT_NOT_VISIBLE_PAYLOAD_SCHEMA,
    KEYPOINT_CHECKPOINT_PAYLOAD_SCHEMA,
    KeypointCheckpointConflict,
    _checkpoint_payload,
    stage_keypoint_checkpoint,
)
from fisheye.shared.keypoint_origin import (
    MANUAL,
    MANUAL_CODE,
    MANUAL_NOT_VISIBLE,
    MANUAL_NOT_VISIBLE_CODE,
    MISSING,
    MODEL_PREDICTION,
    MODEL_PREDICTION_CODE,
    KEYPOINT_ORIGIN_CODES,
    keypoint_origin_codebook,
)
from fisheye.tune import keypoint_review_backend as mod

from .test_anchored_point_origin import _add_origin_arrays, _apply
from .test_keypoint_review_backend import _checkpoint_runtime, _valid_points

CODES = keypoint_origin_codebook(MISSING, MANUAL, MODEL_PREDICTION, MANUAL_NOT_VISIBLE)
CODES_WITHOUT_MARK = keypoint_origin_codebook(MISSING, MANUAL, MODEL_PREDICTION)
MISSING_CODE = KEYPOINT_ORIGIN_CODES[MISSING]


def _seeded_runtime(tmp_path: Path, *, codes=CODES, recovered: bool = False):
    """Row 0 is a model seed whose third point fell outside the crop (NaN)."""

    store, runtime = _checkpoint_runtime(tmp_path, recovered=recovered)
    session = runtime.review_session
    if not recovered:
        _add_origin_arrays(session.refined, 4, 3, codes=codes)
        session.records_point_origin = True
    else:
        session.refined.attrs["keypoint_origin_codes"] = dict(codes)
    seed = np.asarray(_valid_points(), dtype=np.float64)
    seed[2] = np.nan
    session.kp_roi_arr[0] = seed
    origins = np.asarray(session.refined["keypoint_origin"][0]).copy()
    origins[:] = MODEL_PREDICTION_CODE
    origins[2] = MISSING_CODE
    session.refined["keypoint_origin"][0] = origins
    return store, runtime, seed


def _stored(checkpoint_store, runtime):
    rows = checkpoint_store.conn.execute(
        "SELECT payload_json FROM labeling_session_checkpoints WHERE session_id = ?;",
        (runtime.session_id,),
    ).fetchall()
    return [json.loads(row[0]) for row in rows]


def test_seeded_row_with_a_missing_point_still_refuses_when_unmarked(tmp_path):
    store, runtime, seed = _seeded_runtime(tmp_path)
    try:
        label = runtime.review_session.keypoint_labels[2]
        with pytest.raises(ValueError, match=f"Cannot save incomplete keypoints. Missing: {label}"):
            stage_keypoint_checkpoint(
                store, runtime, user="alice", operation="replace_points",
                points=seed.tolist(),
            )
    finally:
        store.close()


def test_marked_point_saves_applies_and_records_not_visible(tmp_path):
    store, runtime, seed = _seeded_runtime(tmp_path)
    try:
        session = runtime.review_session
        # The browser sends null for the missing point.
        points = [[2.0, 2.0], [5.0, 3.0], [None, None]]
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=points, not_visible=[2],
        )
        (payload,) = _stored(store, runtime)
        assert payload["schema"] == KEYPOINT_CHECKPOINT_NOT_VISIBLE_PAYLOAD_SCHEMA
        assert payload["not_visible_points"] == [2]
        assert payload["points"][2] == [None, None]

        result = _apply(store, runtime, "apply-not-visible")

        assert result["applied_checkpoint_count"] == 1
        stored = np.asarray(session.kp_roi_arr[0])
        np.testing.assert_array_equal(stored[:2], seed[:2])
        assert np.isnan(stored[2]).all()
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]),
            [MODEL_PREDICTION_CODE, MODEL_PREDICTION_CODE, MANUAL_NOT_VISIBLE_CODE],
        )
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_manual_edit"][0]), [False, False, True]
        )
        # The codebook is read, never extended.
        assert dict(session.refined.attrs["keypoint_origin_codes"]) == CODES
        # A not-visible point has no confidence.
        assert np.isnan(np.asarray(session.conf_arr[0])[2])

        retry = _apply(store, runtime, "apply-not-visible")
        assert retry["already_applied"] is True
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]),
            [MODEL_PREDICTION_CODE, MODEL_PREDICTION_CODE, MANUAL_NOT_VISIBLE_CODE],
        )
    finally:
        store.close()


def test_moved_and_marked_points_on_one_row(tmp_path):
    store, runtime, _seed = _seeded_runtime(tmp_path)
    try:
        session = runtime.review_session
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=[[4.0, 4.0], [5.0, 3.0], [9.0, 9.0]], not_visible=[2],
        )
        _apply(store, runtime, "apply-mixed")
        stored = np.asarray(session.kp_roi_arr[0])
        np.testing.assert_array_equal(stored[0], [4.0, 4.0])
        # A coordinate the browser sent for a marked point is not kept.
        assert np.isnan(stored[2]).all()
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]),
            [MANUAL_CODE, MODEL_PREDICTION_CODE, MANUAL_NOT_VISIBLE_CODE],
        )
    finally:
        store.close()


def test_placing_a_point_marked_not_visible_makes_it_manual(tmp_path):
    store, runtime, _seed = _seeded_runtime(tmp_path)
    try:
        session = runtime.review_session
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=[[2.0, 2.0], [5.0, 3.0], [None, None]], not_visible=[2],
        )
        _apply(store, runtime, "apply-mark")
        assert store.mark_session_checkpoint_apply_effects_complete(
            task_id="task-a", component_name="keypoints", apply_id="apply-mark"
        )
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=[[2.0, 2.0], [5.0, 3.0], [3.0, 7.0]],
        )
        _apply(store, runtime, "apply-place")
        np.testing.assert_array_equal(np.asarray(session.kp_roi_arr[0])[2], [3.0, 7.0])
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]),
            [MODEL_PREDICTION_CODE, MODEL_PREDICTION_CODE, MANUAL_CODE],
        )
    finally:
        store.close()


def test_roi_payload_reports_support_and_marked_points(tmp_path):
    store, runtime, _seed = _seeded_runtime(tmp_path)
    try:
        session = runtime.review_session
        before = mod.load_roi_payload(session, position=0)
        assert before["not_visible_supported"] is True
        assert before["not_visible"] == []
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=[[2.0, 2.0], [5.0, 3.0], [None, None]], not_visible=[2],
        )
        _apply(store, runtime, "apply-payload")
        after = mod.load_roi_payload(session, position=0)
        assert after["not_visible"] == [2]
        assert after["points"][2] == [None, None]
    finally:
        store.close()


def _refusal(tmp_path, **kwargs):
    store, runtime, seed = _seeded_runtime(tmp_path, **kwargs)
    try:
        codes_before = dict(runtime.review_session.refined.attrs["keypoint_origin_codes"])
        payload = mod.load_roi_payload(runtime.review_session, position=0)
        with pytest.raises(ValueError, match="Cannot mark a point not visible") as caught:
            stage_keypoint_checkpoint(
                store, runtime, user="alice", operation="replace_points",
                points=seed.tolist(), not_visible=[2],
            )
        assert _stored(store, runtime) == []
        assert dict(runtime.review_session.refined.attrs["keypoint_origin_codes"]) == codes_before
        return str(caught.value), payload
    finally:
        store.close()


def test_run_that_does_not_declare_the_code_refuses_the_mark(tmp_path):
    message, payload = _refusal(tmp_path, codes=CODES_WITHOUT_MARK)
    assert "does not declare manual_not_visible=6" in message
    assert payload["not_visible_supported"] is False


def test_recovered_run_refuses_the_mark_even_if_it_declares_the_code(tmp_path):
    message, payload = _refusal(tmp_path, recovered=True)
    assert "crop-only runs" in message
    assert payload["not_visible_supported"] is False


def test_run_without_origin_arrays_refuses_the_mark(tmp_path):
    store, runtime = _checkpoint_runtime(tmp_path, recovered=False)
    try:
        with pytest.raises(ValueError, match="records no per-point origin"):
            stage_keypoint_checkpoint(
                store, runtime, user="alice", operation="replace_points",
                points=[[2.0, 2.0], [5.0, 3.0], [None, None]], not_visible=[2],
            )
        assert mod.load_roi_payload(runtime.review_session, position=0)[
            "not_visible_supported"
        ] is False
    finally:
        store.close()


@pytest.mark.parametrize("marks", [[3], [-1], [1, 1], [True], ["2"]])
def test_bad_point_indices_are_refused(tmp_path, marks):
    store, runtime, seed = _seeded_runtime(tmp_path)
    try:
        with pytest.raises(ValueError):
            stage_keypoint_checkpoint(
                store, runtime, user="alice", operation="replace_points",
                points=seed.tolist(), not_visible=marks,
            )
    finally:
        store.close()


def test_mark_is_refused_on_operations_without_points(tmp_path):
    store, runtime, _seed = _seeded_runtime(tmp_path)
    try:
        with pytest.raises(ValueError, match="does not accept not-visible points"):
            stage_keypoint_checkpoint(
                store, runtime, user="alice", operation="mark_no_keypoints",
                not_visible=[2],
            )
    finally:
        store.close()


def test_saves_without_a_mark_keep_the_v1_payload_bytes(tmp_path):
    store, runtime, _seed = _seeded_runtime(tmp_path)
    try:
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=_valid_points(), not_visible=[],
        )
        (payload,) = _stored(store, runtime)
        assert payload == {
            "schema": KEYPOINT_CHECKPOINT_PAYLOAD_SCHEMA,
            "operation": "replace_points",
            "points": _valid_points(),
        }
    finally:
        store.close()


@pytest.mark.parametrize(
    "payload",
    [
        # v1 never carries marks.
        {"schema": KEYPOINT_CHECKPOINT_PAYLOAD_SCHEMA, "operation": "replace_points",
         "points": [], "not_visible_points": [2]},
        # v2 always carries at least one mark, on a points save.
        {"schema": KEYPOINT_CHECKPOINT_NOT_VISIBLE_PAYLOAD_SCHEMA,
         "operation": "replace_points", "points": []},
        {"schema": KEYPOINT_CHECKPOINT_NOT_VISIBLE_PAYLOAD_SCHEMA,
         "operation": "replace_points", "points": [], "not_visible_points": []},
        {"schema": KEYPOINT_CHECKPOINT_NOT_VISIBLE_PAYLOAD_SCHEMA,
         "operation": "mark_no_keypoints", "not_visible_points": [2]},
        {"schema": KEYPOINT_CHECKPOINT_NOT_VISIBLE_PAYLOAD_SCHEMA,
         "operation": "replace_points", "points": [], "not_visible_points": ["2"]},
    ],
)
def test_malformed_stored_payloads_are_refused(payload):
    with pytest.raises(KeypointCheckpointConflict):
        _checkpoint_payload({"payload": payload})


# --- the browser's HTTP Save and Apply -----------------------------------------


def test_http_save_and_apply_of_a_marked_point(tmp_path):
    from .test_labeling_web_routes import _json_request, _running_server

    store, runtime, seed = _seeded_runtime(tmp_path)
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
            refused_status, refused = _json_request(
                url, f"{base}/save", method="POST",
                payload={"points": roi["points"], "target_token": token},
            )
            save_status, saved = _json_request(
                url, f"{base}/save", method="POST",
                payload={"points": roi["points"], "not_visible": [2], "target_token": token},
            )
            apply_status, applied = _json_request(
                url, f"{base}/apply", method="POST",
                payload={
                    "apply_id": "http-not-visible",
                    "checkpoint_snapshot_sha256": saved["state"]["checkpoint_snapshot_sha256"],
                    "target_token": token,
                },
            )

        assert roi["not_visible_supported"] is True
        assert roi["points"][2] == [None, None]
        assert refused_status == 400
        assert "Cannot save incomplete keypoints" in json.dumps(refused)
        assert save_status == 200, saved
        assert saved["roi"]["not_visible"] == [2]
        assert apply_status == 200, applied
        assert applied["result"]["applied_checkpoint_count"] == 1
        assert np.isnan(np.asarray(session.kp_roi_arr[0])[2]).all()
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]),
            [MODEL_PREDICTION_CODE, MODEL_PREDICTION_CODE, MANUAL_NOT_VISIBLE_CODE],
        )
    finally:
        store.close()
