"""Boxes centred on a reviewed keypoint become an unreviewed candidate run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.detect_review_basis import (
    REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
    WRITTEN_BOXES_KEY,
    written_boxes_record,
)
from fisheye.flow import probes
from fisheye.shared import detect_review_basis
from fisheye.shared.detect_review_box_binding import (
    BOX_BINDING_ATTR,
    BOX_BINDING_STATUS_KEY,
    write_box_binding_at_acceptance,
)
from fisheye.shared.zarr import training_dataset_composition as composition
from fisheye.shared.zarr.detect_training_box_source import (
    NamedRefinedRunError,
    admit_named_refined_detect_run,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import accept_detect_review
from fisheye.utils import seed_refined_detect_from_keypoint_anchor as seed
from fisheye.utils.validate_refined_detect_run import validate_refined_detect_run

from tests.unit.fisheye import test_reviewed_keypoint_selection as keypoint_fixtures
from tests.unit.fisheye import test_training_store_chain as chain_fixtures
from tests.unit.fisheye.test_training_store_chain import (  # noqa: F401  (fixtures)
    _node_scratch_outside_tmp,
    no_registry,
)

KEYPOINTS_RUN = "head_reviewed_v1"
NEW_RUN = "refined_swim_bladder_boxes_v1"
# The fixture camera frame is 120 wide and 90 high; its three accepted boxes are
# 20 x 20 px, centred at (20, 30); each crop is 16 x 16 px with its corner at (12, 22).
FRAME_W, FRAME_H = 120.0, 90.0
SWIM_BLADDER_IN_CROP = [(4.0, 9.0), (15.0, 2.0), (8.5, 8.5)]
SKELETON = "pose_skel_anchor_test_v1"
LABELS = ["swim_bladder", "eye_left", "eye_right"]


def _open(store: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _store(tmp_path: Path, monkeypatch, *, state: str | None = "approved",
           usable=(True, True, True), swim_bladder=SWIM_BLADDER_IN_CROP) -> Path:
    """A store built by the real tools up to crops, plus a reviewed keypoint run."""

    store, _ = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)
    chain_fixtures._add_crops(store, tmp_path)
    root = _open(store, "r+")
    root.attrs["sampled_training_base_publication"] = {"publication_status": "complete"}
    points = np.full((3, len(LABELS), 2), 1.0, dtype=np.float64)
    points[:, LABELS.index("swim_bladder"), :] = np.asarray(swim_bladder, dtype=np.float64)
    keypoint_fixtures._add_run(
        root, KEYPOINTS_RUN, crop=chain_fixtures.CROP_RUN, skeleton=SKELETON,
        labels=LABELS, state=state, usable=usable, points=points,
    )
    return store


def _seed(store: Path, **overrides):
    arguments = dict(keypoints_run=KEYPOINTS_RUN, anchor="swim_bladder", run_name=NEW_RUN)
    arguments.update(overrides)
    return seed.seed_refined_detect_from_keypoint_anchor(store, **arguments)


def _tree_bytes(folder: Path) -> dict[str, bytes]:
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def test_a_dry_run_reports_the_boxes_and_writes_nothing(
    tmp_path: Path, monkeypatch, no_registry: Path
) -> None:
    store = _store(tmp_path, monkeypatch)
    before = _tree_bytes(store)

    report = _seed(store)

    assert report["status"] == "would_write"
    assert (report["boxes"], report["frames_with_boxes"]) == (3, 3)
    assert report["source_refined_run"] == chain_fixtures.REFINED_RUN
    assert report["crop_run"] == chain_fixtures.CROP_RUN
    assert report["box_size_px"] == pytest.approx([20.0, 20.0])
    assert report["boxes_cut_at_frame_edge"] == 0
    assert _tree_bytes(store) == before
    assert not no_registry.exists()


def test_apply_writes_one_candidate_box_per_accepted_box_centred_on_the_keypoint(
    tmp_path: Path, monkeypatch, no_registry: Path, capsys
) -> None:
    store = _store(tmp_path, monkeypatch)
    accepted = store / "refined_detect_runs" / chain_fixtures.REFINED_RUN
    crops = store / "crop_runs" / chain_fixtures.CROP_RUN
    accepted_before, crops_before = _tree_bytes(accepted), _tree_bytes(crops)

    report = _seed(store, apply=True)

    assert report["status"] == "written"
    # The new rows have no detector row behind them, and the run still passes
    # Palette's identity rules for a refined detect run.
    identity = validate_refined_detect_run(
        store, refined_family_path="refined_detect_runs", run_name=NEW_RUN,
        require_source_detect_exists=False,
    )
    assert identity["status"] == "ok" and identity["identity_validation"]["ok"] is True
    root = _open(store)
    run = root["refined_detect_runs"][NEW_RUN]
    instances = run["instances"]
    boxes = np.asarray(instances["bbox_norm_coords"][:], dtype=np.float64)
    # Crop corner plus the labelled position, over the camera frame.
    expected_centres = [((12 + x) / FRAME_W, (22 + y) / FRAME_H) for x, y in SWIM_BLADDER_IN_CROP]
    assert boxes[:, :2] == pytest.approx(np.asarray(expected_centres), abs=1e-6)
    assert boxes[:, 2:] == pytest.approx(np.tile([20 / FRAME_W, 20 / FRAME_H], (3, 1)), abs=1e-6)
    assert np.asarray(instances["frame_indices"][:]).tolist() == [0, 1, 2]
    assert not np.asarray(instances["manual_edit_flags"][:]).any()

    # An unreviewed candidate: never selected, never a review.
    assert run.attrs["stage_selector_eligible"] is False
    assert "detect_review_status" not in run.attrs
    for selector in ("latest", "latest_complete", "authoritative_run"):
        assert root["refined_detect_runs"].attrs.get(selector) != NEW_RUN
    assert f"detect_frame_decision_runs/{NEW_RUN}" not in root
    record = run.attrs[seed.SOURCE_ANCHOR_ATTR]
    assert record["schema_id"] == "palette.refined_detect_keypoint_anchor_boxes"
    assert record["review_state"] == "unreviewed_candidate"
    assert record["anchor"] == "swim_bladder"
    assert record["keypoints_run"] == f"refined_keypoints_runs/{KEYPOINTS_RUN}"
    assert record["source_refined_run"] == f"refined_detect_runs/{chain_fixtures.REFINED_RUN}"
    assert record["keypoints_review_status"]["state"] == "approved"
    assert record["size_rule"] == seed.SIZE_RULE
    assert (record["box_count"], record["boxes_cut_at_frame_edge"]) == (3, 0)
    # The record holds a digest of the boxes as written, for acceptance to compare.
    assert record[WRITTEN_BOXES_KEY] == written_boxes_record(
        instances["frame_indices"][:], instances["bbox_norm_coords"][:]
    )

    # The accepted review and the crops cut from it are byte for byte as they were.
    assert _tree_bytes(accepted) == accepted_before
    assert _tree_bytes(crops) == crops_before

    # The new run goes through the same review and acceptance as any other.
    backend.resolve_review_context(str(store), refined_run=NEW_RUN, include_all=True)
    assert accept_detect_review.main([
        str(store), "--refined-run", NEW_RUN, "--strict", "--state", "approved",
        "--intended-use", "training", "--reviewer", "tester",
        "--selector-ineligible-candidate", "--json",
    ]) == 0
    assert _open(store)["refined_detect_runs"][NEW_RUN].attrs["detect_review_status"]["state"] == "approved"
    # A second run of the same name is refused.
    with pytest.raises(ValueError, match="already exists"):
        _seed(store, apply=True)
    assert not no_registry.exists()
    capsys.readouterr()


def _accept_on_the_keypoints(store: Path, capsys) -> tuple[int, dict]:
    capsys.readouterr()
    code = accept_detect_review.main([
        str(store), "--refined-run", NEW_RUN, "--strict", "--state", "approved",
        "--method", "algorithmic", "--intended-use", "training", "--reviewer", "tester",
        "--notes", "Accepted on the user's decision.",
        "--review-basis", REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
        "--selector-ineligible-candidate", "--json",
    ])
    return code, json.loads(capsys.readouterr().out)


def test_the_keypoints_review_covers_the_run_only_while_its_boxes_are_untouched(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store = _store(tmp_path, monkeypatch)
    _seed(store, apply=True)
    boxes = _open(store, "r+")["refined_detect_runs"][NEW_RUN]["instances"]["bbox_norm_coords"]
    written = np.asarray(boxes[:])
    edited = written.copy()
    edited[1, 0] += 0.01  # a box moved after seeding, as the labeling app would
    boxes[:] = edited

    code, out = _accept_on_the_keypoints(store, capsys)

    assert code == 1 and "not the boxes its tool placed on the reviewed keypoints" in out["error"]
    assert "detect_review_status" not in _open(store)["refined_detect_runs"][NEW_RUN].attrs

    # Put back as written, the same run is accepted.
    boxes[:] = written
    code, out = _accept_on_the_keypoints(store, capsys)
    assert code == 0, out
    status = _open(store)["refined_detect_runs"][NEW_RUN].attrs["detect_review_status"]
    assert status["review_basis"] == REVIEW_BASIS_DERIVED_FROM_KEYPOINTS
    assert status["review_basis_evidence"]["boxes_at_acceptance"]["row_count"] == 3


def test_a_box_that_would_cross_the_frame_edge_is_cut_at_the_edge(
    tmp_path: Path, monkeypatch
) -> None:
    store = _store(tmp_path, monkeypatch, swim_bladder=[(4.0, 9.0), (15.0, 2.0), (3.0, 4.0)])
    origin = _open(store, "r+")["crop_runs"][chain_fixtures.CROP_RUN]["roi_coordinates_full"]
    values = np.asarray(origin[:])
    values[2] = (0, 0)  # this crop sits in the frame's corner
    origin[:] = values

    report = _seed(store, apply=True)

    assert report["boxes_cut_at_frame_edge"] == 1
    box = np.asarray(_open(store)["refined_detect_runs"][NEW_RUN]["instances"]["bbox_norm_coords"][2])
    # Centred on (3, 4), a 20 px box runs from -7 to 13 and from -6 to 14.
    assert box == pytest.approx([6.5 / FRAME_W, 7.0 / FRAME_H, 13 / FRAME_W, 14 / FRAME_H], abs=1e-6)


@pytest.mark.parametrize(
    ("store_options", "seed_options", "message"),
    [
        ({"state": "needs_review"}, {}, "is not approved for training"),
        ({"state": None}, {}, "is not approved for training"),
        ({}, {"keypoints_run": "absent"}, "has no refined keypoint run 'absent'"),
        ({}, {"anchor": "tail_tip"}, "has no point named 'tail_tip'"),
        ({"swim_bladder": [(4.0, 9.0), (np.nan, np.nan), (8.5, 8.5)]}, {},
         "1 reviewed row.s. have no 'swim_bladder' position"),
        ({"usable": (True, False, True)}, {}, "1 of 3 accepted boxes have no reviewed keypoint row"),
    ],
)
def test_the_seed_is_refused_when_the_labels_do_not_cover_every_accepted_box(
    tmp_path: Path, monkeypatch, store_options: dict, seed_options: dict, message: str
) -> None:
    store = _store(tmp_path, monkeypatch, **store_options)
    before = _tree_bytes(store)
    with pytest.raises(ValueError, match=message):
        _seed(store, apply=True, **seed_options)
    assert _tree_bytes(store) == before


def test_the_seed_is_refused_on_a_box_review_nobody_accepted_and_on_an_unpublished_base(
    tmp_path: Path, monkeypatch
) -> None:
    store = _store(tmp_path, monkeypatch)
    root = _open(store, "r+")
    run = root["refined_detect_runs"][chain_fixtures.REFINED_RUN]
    status = dict(run.attrs["detect_review_status"])
    run.attrs["detect_review_status"] = {**status, "state": "pending"}
    with pytest.raises(ValueError, match="is not accepted for training"):
        _seed(store, apply=True)
    run.attrs["detect_review_status"] = status

    del root.attrs["sampled_training_base_publication"]
    with pytest.raises(ValueError, match="not a published sampled training base"):
        _seed(store, apply=True)
    assert NEW_RUN not in _open(store)["refined_detect_runs"]


def test_the_command_is_a_dry_run_unless_told_to_apply(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store = _store(tmp_path, monkeypatch)
    capsys.readouterr()
    assert seed.main([str(store), "--keypoints-run", KEYPOINTS_RUN,
                      "--run-name", NEW_RUN, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["status"], report["anchor"], report["boxes"]) == ("would_write", "swim_bladder", 3)
    assert NEW_RUN not in _open(store)["refined_detect_runs"]


# --------------------------------------------------------------------------
# the basis is checked again by everything that takes the run for training


def _accepted_on_the_keypoints(
    tmp_path: Path, monkeypatch, capsys, *, before_box_bindings: bool = False
) -> Path:
    """The anchor run accepted on the keypoints; optionally as before box bindings existed."""

    store = _store(tmp_path, monkeypatch)
    _seed(store, apply=True)
    if before_box_bindings:
        with chain_fixtures.accepting_as_before_box_bindings():
            code, out = _accept_on_the_keypoints(store, capsys)
        run = _open(store)["refined_detect_runs"][NEW_RUN]
        assert BOX_BINDING_ATTR not in run.attrs
        assert BOX_BINDING_STATUS_KEY not in run.attrs["detect_review_status"]
    else:
        code, out = _accept_on_the_keypoints(store, capsys)
    assert code == 0, out
    return store


def _crop_gate(store: Path) -> None:
    composition.validate_training_detection_review_base(
        store, detect_run_id=chain_fixtures.DETECT_RUN, refined_run_id=NEW_RUN
    )


def _admit(store: Path) -> dict:
    return admit_named_refined_detect_run(_open(store), NEW_RUN, archive_path=store)


def _move_a_box(store: Path) -> None:
    boxes = _open(store, "r+")["refined_detect_runs"][NEW_RUN]["instances"]["bbox_norm_coords"]
    row = np.asarray(boxes[1])
    row[0] += 0.01
    boxes[1] = row


def test_a_basis_run_accepted_with_a_binding_is_refused_once_the_binding_is_removed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store = _accepted_on_the_keypoints(tmp_path, monkeypatch, capsys)
    _crop_gate(store)
    assert _admit(store)["boxes_bound_to_approval"] == "compared_with_boxes_at_acceptance"

    # The basis still holds, and the status says the approval was made with a
    # binding: without it the run is refused, basis or not.
    del _open(store, "r+")["refined_detect_runs"][NEW_RUN].attrs[BOX_BINDING_ATTR]

    removed = "records that the approval was made with a box binding"
    with pytest.raises(composition.TrainingDatasetCompositionError, match=removed):
        _crop_gate(store)
    with pytest.raises(NamedRefinedRunError, match=removed):
        _admit(store)
    capsys.readouterr()


def test_the_crop_gate_checks_the_keypoints_basis_again(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # A run accepted before acceptance bound its boxes has only its basis to
    # say its boxes are the ones placed on the reviewed keypoints. The crop
    # gate used to pass such a run after a box was moved; the admission did not.
    store = _accepted_on_the_keypoints(tmp_path, monkeypatch, capsys, before_box_bindings=True)
    _crop_gate(store)
    assert _admit(store)["boxes_bound_to_approval"] == "compared_with_boxes_at_acceptance"
    _move_a_box(store)

    refused = "its review basis no longer holds: The run's boxes are not the boxes its tool placed"
    with pytest.raises(composition.TrainingDatasetCompositionError, match=refused) as gate:
        _crop_gate(store)
    assert str(gate.value).startswith(f"refined_detect_runs/{NEW_RUN}: ")
    with pytest.raises(probes.ProbeNotSatisfied, match=refused):
        probes.detection_review_approved({
            "training_zarr": str(store), "detect_run": chain_fixtures.DETECT_RUN,
            "refined_run": NEW_RUN,
        })
    with pytest.raises(NamedRefinedRunError, match="not the boxes its tool placed") as named:
        _admit(store)
    # Each refusal names the run once.
    assert str(named.value).count(f"refined_detect_runs/{NEW_RUN}") == 1
    assert str(gate.value).count(f"refined_detect_runs/{NEW_RUN}") == 1
    capsys.readouterr()


def _rewrite_status(store: Path, **changes) -> None:
    run = _open(store, "r+")["refined_detect_runs"][NEW_RUN]
    run.attrs["detect_review_status"] = {**dict(run.attrs["detect_review_status"]), **changes}


NO_BOXES_RECORDED = (
    "its review status records no boxes for its acceptance "
    "\\(review_basis_evidence.boxes_at_acceptance is absent\\)"
)


def _evidence_without_boxes(store: Path) -> None:
    # What an acceptance on this basis recorded before it recorded the boxes.
    run = _open(store, "r+")["refined_detect_runs"][NEW_RUN]
    status = dict(run.attrs["detect_review_status"])
    evidence = dict(status["review_basis_evidence"])
    del evidence["boxes_at_acceptance"]
    run.attrs["detect_review_status"] = {**status, "review_basis_evidence": evidence}


def _record_without_written_boxes(store: Path) -> None:
    # What the anchor tool wrote before it recorded a digest of its boxes.
    run = _open(store, "r+")["refined_detect_runs"][NEW_RUN]
    record = dict(run.attrs[detect_review_basis.SOURCE_KEYPOINT_ANCHOR_ATTR])
    del record[WRITTEN_BOXES_KEY]
    run.attrs[detect_review_basis.SOURCE_KEYPOINT_ANCHOR_ATTR] = record


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        # Three kinds of run accepted on this basis by earlier code. The crop
        # gate did not check a basis before 2026-12-24 and passed them; none
        # of them carries what the check compares.
        (_evidence_without_boxes, NO_BOXES_RECORDED),
        (lambda store: _rewrite_status(store, review_basis_evidence=None), NO_BOXES_RECORDED),
        (_record_without_written_boxes,
         "The run's record holds no digest of the boxes its tool wrote \\(written_boxes\\)"),
        (lambda store: _rewrite_status(store, review_basis="derived_from_something_else"),
         "Unknown review basis 'derived_from_something_else'; expected one of"),
        # A status that is no longer as the acceptance wrote it.
        (lambda store: _rewrite_status(store, method="manual"),
         "review basis 'derived_from_reviewed_keypoints' is not recorded with method 'manual'"),
        (lambda store: _rewrite_status(
            store, review_basis_evidence={"boxes_at_acceptance": {"row_count": 3}}),
         "its boxes are not the boxes recorded when it was accepted"),
    ],
)
def test_a_basis_that_is_unknown_or_no_longer_as_recorded_is_refused_by_gate_and_admission(
    tmp_path: Path, monkeypatch, capsys, change, reason: str
) -> None:
    # Accepted as before box bindings existed, so these cases are about the basis.
    store = _accepted_on_the_keypoints(tmp_path, monkeypatch, capsys, before_box_bindings=True)
    _crop_gate(store)
    change(store)

    with pytest.raises(composition.TrainingDatasetCompositionError, match=reason) as gate:
        _crop_gate(store)
    with pytest.raises(NamedRefinedRunError, match=reason) as named:
        _admit(store)
    # Nothing was recorded, so the refusal does not say the boxes differ.
    if reason == NO_BOXES_RECORDED:
        for refusal in (gate, named):
            assert "not the boxes recorded" not in str(refusal.value)
            assert "accept_detect_review --review-basis derived_from_reviewed_keypoints" in str(refusal.value)
    capsys.readouterr()


def test_a_basis_added_to_the_table_is_checked_without_any_caller_changing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store = _accepted_on_the_keypoints(tmp_path, monkeypatch, capsys)
    asked: list[tuple[str, str]] = []

    def _check(refined_run, root) -> dict:
        asked.append((refined_run.path, str(root.attrs["zarr_purpose"])))
        if refined_run.attrs.get("evidence_withdrawn"):
            raise detect_review_basis.ReviewBasisError("the evidence of this basis is gone")
        return {"run_record": "a_record_of_the_new_tool"}

    monkeypatch.setitem(
        detect_review_basis._REVIEW_BASES,
        "derived_from_a_new_source",
        detect_review_basis.ReviewBasis(method="algorithmic", check=_check),
    )
    _rewrite_status(
        store, review_basis="derived_from_a_new_source",
        review_basis_evidence={"run_record": "a_record_of_the_new_tool"},
    )
    # Bound again, as an acceptance on the new basis would bind it: the
    # earlier binding names the status as it was.
    write_box_binding_at_acceptance(_open(store, "r+")["refined_detect_runs"][NEW_RUN], NEW_RUN)

    _crop_gate(store)
    assert _admit(store)["review"]["review_basis"] == "derived_from_a_new_source"
    assert asked == [(f"refined_detect_runs/{NEW_RUN}", "training")] * 3

    _open(store, "r+")["refined_detect_runs"][NEW_RUN].attrs["evidence_withdrawn"] = True
    with pytest.raises(composition.TrainingDatasetCompositionError, match="the evidence of this basis is gone"):
        _crop_gate(store)
    with pytest.raises(NamedRefinedRunError, match="the evidence of this basis is gone"):
        _admit(store)
    capsys.readouterr()
