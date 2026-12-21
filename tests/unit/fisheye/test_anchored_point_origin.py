"""Anchored keypoint runs with per-point origin record manual edits.

Design: docs/design/2026-12-09-one-keypoint-labelling-workflow, PR 2 (per-point
provenance on anchored runs). An anchored refined run that carries aligned
``keypoint_origin`` and ``keypoint_manual_edit`` arrays, and declares
``manual`` in ``keypoint_origin_codes``, records each changed point as manual,
through the real labeling-server checkpoint and Apply path. Its untouched
points keep their origin. Anchored runs have no ``training_eligible`` and
none is created. Anchored runs without the arrays save exactly as before, and
a run whose arrays cannot be recorded correctly is refused when opened.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fisheye.labeling.web_keypoint_checkpoint_apply import apply_keypoint_checkpoints
from fisheye.labeling.web_keypoint_checkpoints import (
    _row_state_document,
    keypoint_checkpoint_state,
    stage_keypoint_checkpoint,
)
from fisheye.shared.keypoint_origin import (
    MANUAL,
    MANUAL_CODE,
    MISSING,
    MODEL_PREDICTION,
    MODEL_PREDICTION_CODE,
    keypoint_origin_codebook,
)
from fisheye.tune import keypoint_review_backend as mod
from fisheye.tune.recovered_keypoint_review import anchored_point_origin_gaps

from .test_keypoint_review_backend import (
    _FakeArray,
    _FakeGroup,
    _build_fake_review_root,
    _checkpoint_runtime,
    _valid_points,
)

CANDIDATE_CODES = keypoint_origin_codebook(MISSING, MANUAL, MODEL_PREDICTION)


def _add_origin_arrays(refined, rows: int, points: int, *, codes=CANDIDATE_CODES):
    refined["keypoint_origin"] = _FakeArray(
        np.full((rows, points), MODEL_PREDICTION_CODE, dtype=np.uint8)
    )
    refined["keypoint_manual_edit"] = _FakeArray(np.zeros((rows, points), dtype=bool))
    if codes is not None:
        refined.attrs["keypoint_origin_codes"] = dict(codes)


def _anchored_runtime(tmp_path: Path):
    store, runtime = _checkpoint_runtime(tmp_path, recovered=False)
    session = runtime.review_session
    _add_origin_arrays(session.refined, 4, 3)
    session.records_point_origin = True
    session.kp_roi_arr[0] = np.asarray(_valid_points(), dtype=np.float64)
    return store, runtime


def _apply(store, runtime, apply_id: str):
    state = keypoint_checkpoint_state(store, runtime)
    return apply_keypoint_checkpoints(
        store,
        runtime,
        mod,
        apply_id=apply_id,
        checkpoint_snapshot_sha256=str(state["checkpoint_snapshot_sha256"]),
    )


# --- the gate ---------------------------------------------------------------


def _refined_with_points(rows: int = 3, points: int = 4) -> _FakeGroup:
    return _FakeGroup(
        {"keypoints_roi": _FakeArray(np.zeros((rows, points, 2)))}, attrs={}
    )


def test_run_without_origin_arrays_records_nothing():
    assert anchored_point_origin_gaps(_refined_with_points()) is None


def test_aligned_arrays_with_manual_declared_can_record():
    refined = _refined_with_points()
    _add_origin_arrays(refined, 3, 4)
    assert anchored_point_origin_gaps(refined) == []


def test_one_array_without_the_other_is_a_gap():
    refined = _refined_with_points()
    _add_origin_arrays(refined, 3, 4)
    del refined["keypoint_manual_edit"]
    assert anchored_point_origin_gaps(refined) == ["missing keypoint_manual_edit"]


def test_misaligned_origin_is_a_gap():
    refined = _refined_with_points()
    _add_origin_arrays(refined, 3, 4)
    refined["keypoint_origin"] = _FakeArray(np.zeros((3, 5), dtype=np.uint8))
    assert anchored_point_origin_gaps(refined) == [
        "keypoint_origin shape (3, 5) is not (rows, points) (3, 4)"
    ]


@pytest.mark.parametrize(
    "codes",
    [None, {"missing": 0, "model_prediction": 5}, {"manual": 7}],
)
def test_codebook_must_declare_manual_with_its_code(codes):
    refined = _refined_with_points()
    _add_origin_arrays(refined, 3, 4, codes=codes)
    assert anchored_point_origin_gaps(refined) == [
        f"keypoint_origin_codes does not declare manual={MANUAL_CODE}"
    ]


# --- opening a session --------------------------------------------------------


def _open(monkeypatch, root):
    monkeypatch.setattr(mod, "open_zarr_root", lambda *_a, **_k: root)
    return mod.resolve_review_session("in-memory", include_all=True)


def test_anchored_run_without_arrays_opens_as_before(monkeypatch):
    root, _, _ = _build_fake_review_root(3)
    session = _open(monkeypatch, root)
    assert session.recovered_roi_only is False
    assert session.records_point_origin is False


def test_anchored_run_with_arrays_records_point_origin(monkeypatch):
    root, refined_parent, _ = _build_fake_review_root(3)
    _add_origin_arrays(refined_parent["refined_1"], 3, 3)
    session = _open(monkeypatch, root)
    assert session.recovered_roi_only is False
    assert session.records_point_origin is True


def test_anchored_run_with_unrecordable_arrays_is_refused(monkeypatch):
    root, refined_parent, _ = _build_fake_review_root(3)
    _add_origin_arrays(refined_parent["refined_1"], 3, 3, codes=None)
    with pytest.raises(RuntimeError, match="cannot record per-point origin"):
        _open(monkeypatch, root)


def test_immutable_base_with_origin_arrays_is_refused(monkeypatch):
    root, refined_parent, _ = _build_fake_review_root(3)
    refined = refined_parent["refined_1"]
    _add_origin_arrays(refined, 3, 3)
    refined.attrs["artifact_mutability"] = "immutable_snapshot"
    with pytest.raises(RuntimeError, match="Immutable .* per-point origin"):
        _open(monkeypatch, root)


# --- saving through the labeling server ---------------------------------------


def test_apply_marks_only_the_moved_point_manual_and_is_idempotent(tmp_path):
    store, runtime = _anchored_runtime(tmp_path)
    try:
        session = runtime.review_session
        updated = np.asarray(_valid_points(), dtype=np.float64)
        updated[0] = [4.0, 4.0]
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=updated.tolist(),
        )
        result = _apply(store, runtime, "apply-anchored")

        assert result["applied_checkpoint_count"] == 1
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]),
            [MANUAL_CODE, MODEL_PREDICTION_CODE, MODEL_PREDICTION_CODE],
        )
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_manual_edit"][0]),
            [True, False, False],
        )
        np.testing.assert_array_equal(np.asarray(session.kp_roi_arr[0]), updated)
        # Other rows are untouched, and no eligibility array appears.
        assert (np.asarray(session.refined["keypoint_origin"][1:]) == MODEL_PREDICTION_CODE).all()
        assert not np.asarray(session.refined["keypoint_manual_edit"][1:]).any()
        assert "training_eligible" not in session.refined

        retry = _apply(store, runtime, "apply-anchored")
        assert retry["already_applied"] is True
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]),
            [MANUAL_CODE, MODEL_PREDICTION_CODE, MODEL_PREDICTION_CODE],
        )
    finally:
        store.close()


def test_apply_of_no_keypoints_marks_cleared_points_manual(tmp_path):
    """Clearing a row is a person's edit, recorded as recovered runs record it."""

    store, runtime = _anchored_runtime(tmp_path)
    try:
        session = runtime.review_session
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="mark_no_keypoints"
        )
        _apply(store, runtime, "apply-clear")

        assert np.isnan(np.asarray(session.kp_roi_arr[0])).all()
        np.testing.assert_array_equal(
            np.asarray(session.refined["keypoint_origin"][0]), [MANUAL_CODE] * 3
        )
        assert np.asarray(session.refined["keypoint_manual_edit"][0]).all()
        assert "training_eligible" not in session.refined
    finally:
        store.close()


def test_row_state_couples_origin_only_when_the_run_records_it(tmp_path):
    store, runtime = _checkpoint_runtime(tmp_path, recovered=False)
    try:
        plain = _row_state_document(runtime.review_session, 0)["fields"]
        assert "keypoint_origin" not in plain
        assert "training_eligible" not in plain
    finally:
        store.close()

    (tmp_path / "with-origin").mkdir()
    store, runtime = _anchored_runtime(tmp_path / "with-origin")
    try:
        fields = _row_state_document(runtime.review_session, 0)["fields"]
        assert {"keypoint_origin", "keypoint_manual_edit"} <= set(fields)
        assert "training_eligible" not in fields
    finally:
        store.close()


def test_anchored_save_without_arrays_writes_no_origin(tmp_path):
    store, runtime = _checkpoint_runtime(tmp_path, recovered=False)
    try:
        session = runtime.review_session
        session.kp_roi_arr[0] = np.asarray(_valid_points(), dtype=np.float64)
        updated = np.asarray(_valid_points(), dtype=np.float64)
        updated[0] = [4.0, 4.0]
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=updated.tolist(),
        )
        _apply(store, runtime, "apply-plain")
        np.testing.assert_array_equal(np.asarray(session.kp_roi_arr[0]), updated)
        assert "keypoint_origin" not in session.refined
        assert "keypoint_manual_edit" not in session.refined
    finally:
        store.close()


def test_apply_computes_the_row_without_touching_origin_before_writing(
    tmp_path, monkeypatch
):
    """The intended row is computed in memory; origin changes only on write."""

    from fisheye.labeling import web_keypoint_checkpoint_apply as apply_mod

    store, runtime = _anchored_runtime(tmp_path)
    try:
        session = runtime.review_session
        updated = np.asarray(_valid_points(), dtype=np.float64)
        updated[0] = [4.0, 4.0]
        stage_keypoint_checkpoint(
            store, runtime, user="alice", operation="replace_points",
            points=updated.tolist(),
        )

        def refuse_write(*_args, **_kwargs):
            raise RuntimeError("stop before the canonical write")

        monkeypatch.setattr(apply_mod, "_write_intended_rows", refuse_write)
        with pytest.raises(RuntimeError, match="stop before the canonical write"):
            _apply(store, runtime, "apply-stopped")

        assert (np.asarray(session.refined["keypoint_origin"][0]) == MODEL_PREDICTION_CODE).all()
        assert not np.asarray(session.refined["keypoint_manual_edit"][0]).any()
    finally:
        store.close()
