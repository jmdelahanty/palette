"""Recording a keypoint review is separate from selecting the recording's run.

Design: docs/design/2026-12-09-one-keypoint-labelling-workflow, section 4
(step 3) and section 11.

- An unanchored (crop-only) run can be reviewed at run level, for training
  only, and never becomes the recording's keypoints.
- In a training zarr a review records the review and sets no single-run
  selector: no ``palette approve`` (``authoritative_run``) and no
  ``keypoint_review_status_latest``.
- An anchored run in an analysis zarr keeps today's behaviour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.keypoint_review_state import (
    KEYPOINT_REVIEW_STATUS_ATTR,
    KEYPOINT_REVIEW_STATUS_LATEST_ATTR,
    infer_zarr_use,
    record_keypoint_review_status_latest,
    review_selects_recording_run,
)
from fisheye.tune import keypoint_review_backend as mod
from fisheye.utils import set_keypoint_review_status

from .mask_tail_apply_refresh_cases import reviewed_archive  # noqa: F401
from .test_keypoint_review_backend import _build_fake_review_root


class _Root:
    def __init__(self, **attrs: object) -> None:
        self.attrs = dict(attrs)


# --- helpers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("attrs", "path", "expected"),
    [
        ({"zarr_purpose": "training"}, None, "training"),
        ({"zarr_use": "analysis"}, "x_training.zarr", "analysis"),
        ({"zarr_purpose": " Training "}, None, "training"),
        ({}, "/r/rec_training.zarr", "training"),
        ({}, "/r/rec_recovered_training.zarr", "training"),
        ({}, "/r/rec_analysis.zarr", "analysis"),
        ({}, "/r/rec.zarr", None),
        ({"zarr_purpose": "other"}, None, None),
    ],
)
def test_infer_zarr_use(attrs, path, expected):
    assert infer_zarr_use(_Root(**attrs), path) == expected


def test_latest_slot_is_written_outside_training_zarrs_only():
    attrs: dict[str, object] = {}
    assert record_keypoint_review_status_latest(
        attrs, "run_a", root=_Root(zarr_purpose="analysis")
    )
    assert attrs == {KEYPOINT_REVIEW_STATUS_LATEST_ATTR: "run_a"}

    attrs = {}
    assert not record_keypoint_review_status_latest(
        attrs, "run_a", root=_Root(zarr_purpose="training")
    )
    assert attrs == {}
    assert not review_selects_recording_run(_Root(), "/r/rec_training.zarr")
    assert review_selects_recording_run(_Root(), "/r/rec.zarr")


# --- the editor's apply_review_status --------------------------------------


@pytest.fixture
def no_authority(monkeypatch):
    def _refuse(*_args, **_kwargs):
        raise AssertionError("palette approve must not run for this review")

    monkeypatch.setattr(mod, "_approve_authoritative_refined_keypoints", _refuse)
    monkeypatch.setattr(mod, "_mirror_authoritative_approval", _refuse)


def _fake_session(monkeypatch, **root_attrs):
    root, refined_parent, _ = _build_fake_review_root(3)
    root.attrs.update(root_attrs)
    monkeypatch.setattr(mod, "open_zarr_root", lambda *_a, **_k: root)
    session = mod.resolve_review_session("in-memory", include_all=True)
    return session, refined_parent


def test_anchored_run_in_training_zarr_records_review_and_sets_no_selector(
    monkeypatch, no_authority
):
    session, parent = _fake_session(monkeypatch, zarr_purpose="training")
    assert session.recovered_roi_only is False
    result = mod.apply_review_status(session, state="approved", reviewer="r")
    assert result["changed"] is True
    assert result["review_status"]["state"] == "approved"
    assert session.refined.attrs[KEYPOINT_REVIEW_STATUS_ATTR]["state"] == "approved"
    assert result["authoritative_approval"] == {
        "attempted": False,
        "reason": "training_zarr_review_only",
    }
    assert KEYPOINT_REVIEW_STATUS_LATEST_ATTR not in parent.attrs
    assert "authoritative_run" not in parent.attrs


def test_anchored_run_in_analysis_zarr_keeps_authority_and_slot(monkeypatch):
    session, parent = _fake_session(monkeypatch, zarr_purpose="analysis")
    calls: list[str] = []

    def _approve(_session, *, state, reviewer, notes):
        calls.append(f"approve:{state}")
        return {"attempted": True, "status": "ok", "envelope": {}}

    def _mirror(_parent, run_name, _payload):
        calls.append(f"mirror:{run_name}")

    monkeypatch.setattr(mod, "_approve_authoritative_refined_keypoints", _approve)
    monkeypatch.setattr(mod, "_mirror_authoritative_approval", _mirror)
    result = mod.apply_review_status(session, state="approved", reviewer="r")
    assert calls == ["approve:approved", "mirror:refined_1"]
    assert result["review_status"]["state"] == "approved"
    assert parent.attrs[KEYPOINT_REVIEW_STATUS_LATEST_ATTR] == "refined_1"


def test_failed_authority_in_analysis_zarr_still_writes_nothing(monkeypatch):
    session, parent = _fake_session(monkeypatch, zarr_purpose="analysis")
    monkeypatch.setattr(
        mod,
        "_approve_authoritative_refined_keypoints",
        lambda *_a, **_k: {"attempted": True, "status": "refused"},
    )
    result = mod.apply_review_status(session, state="approved")
    assert result["changed"] is False
    assert KEYPOINT_REVIEW_STATUS_ATTR not in session.refined.attrs
    assert KEYPOINT_REVIEW_STATUS_LATEST_ATTR not in parent.attrs


def test_unknown_state_is_refused_before_anything(monkeypatch, no_authority):
    session, parent = _fake_session(monkeypatch, zarr_purpose="training")
    with pytest.raises(ValueError):
        mod.apply_review_status(session, state="accepted")
    assert KEYPOINT_REVIEW_STATUS_ATTR not in session.refined.attrs


def _crop_only_session(reviewed_archive):  # noqa: F811
    path, root, result = reviewed_archive
    run = result["paths"]["pose_edit"].split("/")[1]
    session = mod.resolve_review_session(str(path), refined_run=run, include_all=True)
    assert session.recovered_roi_only is True
    return session, root


@pytest.mark.parametrize("state", ["approved", "needs_review", "rejected", "pending"])
def test_crop_only_run_is_reviewable_for_training(
    reviewed_archive, no_authority, state, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(tmp_path / "no_registry.sqlite"))
    session, root = _crop_only_session(reviewed_archive)
    result = mod.apply_review_status(session, state=state, reviewer="r")
    status = result["review_status"]
    assert status["state"] == state
    assert status["intended_use"] == "training"
    assert result["authoritative_approval"] == {
        "attempted": False,
        "reason": "unanchored_run_review_only",
    }
    # No registry knows this zarr, so there is no quality row to refresh.
    assert result["registry_sync"] == {
        "synced": False,
        "reason": "status_context_unavailable",
    }
    reopened = zarr.open_group(str(session.zarr_path), mode="r", use_consolidated=False)
    stored = reopened[f"refined_keypoints_runs/{session.refined_run}"].attrs
    assert stored[KEYPOINT_REVIEW_STATUS_ATTR]["state"] == state
    parent_attrs = reopened["refined_keypoints_runs"].attrs
    assert "authoritative_run" not in parent_attrs
    assert KEYPOINT_REVIEW_STATUS_LATEST_ATTR not in parent_attrs


def test_crop_only_review_refreshes_its_registry_quality_row_only(
    reviewed_archive, no_authority, tmp_path, monkeypatch  # noqa: F811
):
    """The registry learns the run's review; the recording's step does not move."""

    from fisheye.registry.db import Registry
    from fisheye.registry.keypoint_quality_skeleton import (
        query_keypoint_quality_by_skeleton,
    )

    registry_path = tmp_path / "registry.sqlite"
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(registry_path))
    session, _root = _crop_only_session(reviewed_archive)
    zarr_path = Path(str(session.zarr_path))
    registry = Registry(registry_path)
    try:
        registry.register_from_root(
            zarr.open_group(str(zarr_path), mode="r", use_consolidated=False), zarr_path
        )
        dataset_id = registry.conn.execute("SELECT dataset_id FROM datasets;").fetchone()[0]
        before = {
            row["refined_run"]: row
            for row in query_keypoint_quality_by_skeleton(registry.conn)
        }
        # The mask-tail run names its source as a seed run and is still listed.
        assert before[session.refined_run]["review_state"] is None
        assert before[session.refined_run]["source_keypoint_run"] == str(
            session.refined.attrs["source_seed_run"]
        )
        assert before[session.refined_run]["skeleton_id"] == str(
            session.refined.attrs["skeleton_id"]
        )
        steps_before = registry.conn.execute(
            "SELECT step_name, run_name, status FROM recording_step_status ORDER BY 1, 2;"
        ).fetchall()
        steps_before = [tuple(row) for row in steps_before]
    finally:
        registry.close()

    result = mod.apply_review_status(session, state="approved", reviewer="r")
    assert result["registry_sync"] == {
        "synced": True,
        "scope": "keypoint_quality_only",
        "dataset_id": dataset_id,
        "keypoint_quality_rows": len(before),
    }

    registry = Registry(registry_path)
    try:
        approved = query_keypoint_quality_by_skeleton(
            registry.conn,
            skeleton_id=str(session.refined.attrs["skeleton_id"]),
            review_state="approved",
            review_intended_use="training",
        )
        assert [row["refined_run"] for row in approved] == [session.refined_run]
        assert approved[0]["review_reviewer"] == "r"
        steps_after = registry.conn.execute(
            "SELECT step_name, run_name, status FROM recording_step_status ORDER BY 1, 2;"
        ).fetchall()
        assert [tuple(row) for row in steps_after] == steps_before
    finally:
        registry.close()


def test_crop_only_run_refuses_full_recording_use(reviewed_archive, no_authority):  # noqa: F811
    session, _ = _crop_only_session(reviewed_archive)
    with pytest.raises(RuntimeError, match="only be reviewed for training"):
        mod.apply_review_status(
            session, state="approved", intended_use="full_recording"
        )
    assert KEYPOINT_REVIEW_STATUS_ATTR not in session.refined.attrs


def test_crop_only_review_keeps_row_labels_byte_identical(reviewed_archive, no_authority):  # noqa: F811
    session, _ = _crop_only_session(reviewed_archive)
    names = ("keypoints_roi", "usable_keypoints", "keypoint_origin", "keypoint_manual_edit")
    before = {n: np.asarray(session.refined[n][:]).tobytes() for n in names}
    mod.apply_review_status(session, state="approved")
    after = {n: np.asarray(session.refined[n][:]).tobytes() for n in names}
    assert after == before


# --- CLI writers of the latest slot ----------------------------------------


def _cli_archive(tmp_path: Path, name: str, **root_attrs: object) -> Path:
    path = tmp_path / name
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs.update(root_attrs)
    run = root.require_group("refined_keypoints_runs").create_group("refined_a")
    run.attrs["keypoint_labels"] = ["a", "b", "c"]
    return path


@pytest.mark.parametrize(
    ("name", "attrs", "slot_written"),
    [
        ("rec_training.zarr", {"zarr_purpose": "training"}, False),
        ("rec_analysis.zarr", {"zarr_purpose": "analysis"}, True),
    ],
)
def test_set_review_cli_sets_slot_outside_training_zarrs_only(
    tmp_path, name, attrs, slot_written
):
    path = _cli_archive(tmp_path, name, **attrs)
    assert set_keypoint_review_status.main(
        [str(path), "--refined-run", "refined_a", "--state", "approved"]
    ) == 0
    root = zarr.open_group(str(path), mode="r", use_consolidated=False)
    parent = root["refined_keypoints_runs"]
    assert parent["refined_a"].attrs[KEYPOINT_REVIEW_STATUS_ATTR]["state"] == "approved"
    assert (KEYPOINT_REVIEW_STATUS_LATEST_ATTR in parent.attrs) is slot_written
