"""A detection set names the reviewed training candidate it exports, and records it.

Every store here is built by the real tools: the recovered-store fixtures
(frame base, recovered boxes, swim-bladder boxes, acceptance) and the
training-store chain fixtures (detector run, review seed, review, acceptance).
The manifest is written by the real ``prepare_detect_training`` and the set by
the real merged exporter.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
import zarr

from fisheye.diagnostics import prepare_detect_training
from fisheye.shared.detect_review_basis import (
    REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
    REVIEW_BASIS_RECOVERED_HISTORICAL,
)
from fisheye.shared.detect_review_box_binding import BOX_BINDING_ATTR, BOX_BINDING_STATUS_KEY
from fisheye.shared.training_export_source_digest import SOURCE_RUN_DIGESTS_KEY
from fisheye.shared.zarr.detect_frame_decisions import DETECT_FRAME_DECISION_FAMILY
from fisheye.shared.zarr import detect_training_box_source as box_source
from fisheye.shared.zarr.detect_training_box_source import (
    BOXES_COMPARED_WITH_ACCEPTANCE,
    BOX_SOURCES_KEY,
    BOX_SOURCE_KEY,
    BOX_SOURCE_SELECTION_KEY,
    NamedRefinedRunError,
    admit_named_refined_detect_run,
)
from fisheye.shared.zarr.training_base_frames import read_training_base_frames
from fisheye.shared.zarr.training_dataset_composition import (
    TrainingDatasetCompositionError,
    read_reviewed_box_table,
)
from fisheye.training.recovered_training_frame_base import refresh_recovered_store_metadata
from fisheye.training.training_crop_materialization_publication import (
    add_sampled_images_full_crops_to_training_store,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import accept_detect_review
from fisheye.utils import export_detect_training_zarr as export
from fisheye.utils import seed_refined_detect_from_keypoint_anchor as anchor_seed
from fisheye.utils import seed_refined_detect_from_recovered_boxes as box_seed

from tests.unit.fisheye import test_prepare_detect_training_smoke as smoke_fixtures
from tests.unit.fisheye import test_recovered_training_frame_base as recovered
from tests.unit.fisheye import test_reviewed_keypoint_selection as keypoint_fixtures
from tests.unit.fisheye import test_seed_refined_detect_from_keypoint_anchor as anchor_fixtures
from tests.unit.fisheye import test_training_store_chain as chain_fixtures

BOXES_RUN = recovered.BOXES_RUN
ANCHOR_RUN = recovered.ANCHOR_RUN
NO_SURFACE = "No crop_runs, detect_runs, or curated refined detect surface found"
# Fish somewhere else, for a second recording: a box's key is minted from the
# recording, the frame and the box, and one set cannot hold a key twice.
OTHER_FISH_XY = [(360, 350), (580, 560), (760, 200), (100, 450)]


@pytest.fixture(autouse=True)
def no_registry(tmp_path: Path, monkeypatch) -> Path:
    """A registry path that must never come to exist, and an empty working folder."""

    guard = tmp_path / "registry_must_not_be_opened.sqlite"
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(guard))
    monkeypatch.setenv("PALETTE_DISABLE_REGISTRY_WRITES", "1")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    yield guard
    assert not guard.exists()
    assert list(cwd.iterdir()) == []


def _open(store: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _recovered_store(
    tmp_path: Path, capsys, name: str = "rec_a", *, anchor: bool = True, accept_anchor: bool = True,
    before_box_bindings: bool = False,
) -> Path:
    """A recovered store with its accepted boxes and, by default, accepted anchor boxes.

    ``before_box_bindings`` accepts both runs as acceptance did before box
    bindings existed: no binding, and nothing about one in the status.
    """

    if before_box_bindings:
        with chain_fixtures.accepting_as_before_box_bindings():
            store = _recovered_store(
                tmp_path, capsys, name, anchor=anchor, accept_anchor=accept_anchor
            )
        for _name, run in _open(store)["refined_detect_runs"].groups():
            assert BOX_BINDING_ATTR not in run.attrs
            assert BOX_BINDING_STATUS_KEY not in run.attrs.get("detect_review_status", {})
        return store
    with pytest.MonkeyPatch.context() as patch:
        if name != "rec_a":
            patch.setattr(recovered, "FISH_XY", OTHER_FISH_XY)
        store = recovered._recovered_store(tmp_path / f"{name}_recovered_training.zarr")
    recovered._publish(store)
    box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=BOXES_RUN, apply=True)
    code, out = recovered._accept(
        store, BOXES_RUN, basis=REVIEW_BASIS_RECOVERED_HISTORICAL, method="manual", capsys=capsys
    )
    assert code == 0, out
    if anchor:
        anchor_seed.seed_refined_detect_from_keypoint_anchor(
            store, anchor="swim_bladder", run_name=ANCHOR_RUN, source_refined_run=BOXES_RUN,
            apply=True,
        )
        if accept_anchor:
            code, out = recovered._accept(
                store, ANCHOR_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
                method="algorithmic", capsys=capsys,
            )
            assert code == 0, out
    capsys.readouterr()
    return store


def _session_reviewed_recovered_store(
    tmp_path: Path, monkeypatch, capsys, *, before_box_bindings: bool = False
) -> Path:
    """A recovered store whose anchor run was accepted after a review session.

    No review basis is recorded, so nothing compares its boxes with what a
    tool wrote. What ties its boxes to its approval is the box binding the
    acceptance wrote. ``before_box_bindings`` accepts the anchor run as
    acceptance did before box bindings existed.
    """

    store = _recovered_store(tmp_path, capsys, accept_anchor=False)
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    backend.resolve_review_context(str(store), refined_run=ANCHOR_RUN, include_all=True)
    if before_box_bindings:
        with chain_fixtures.accepting_as_before_box_bindings():
            code, out = recovered._accept(store, ANCHOR_RUN, basis=None, method="manual", capsys=capsys)
    else:
        code, out = recovered._accept(store, ANCHOR_RUN, basis=None, method="manual", capsys=capsys)
    assert code == 0, out
    capsys.readouterr()
    return store


def _base_config(tmp_path: Path) -> Path:
    path = tmp_path / "detect_config.yaml"
    if not path.exists():
        smoke_fixtures._write_base_detect_config(path)
    return path


def _prepare(tmp_path: Path, stores: list[Path], *extra: str, out: str = "set") -> Path:
    """Run the real preflight without a registry; return the manifest path."""

    out_config = tmp_path / out / "trial_v001.yaml"
    prepare_detect_training.main([
        *[str(store) for store in stores],
        "--base-config", str(_base_config(tmp_path)),
        "--no-registry", "--set-name", "trial", "--set-version", "1",
        "--out-config", str(out_config),
        *extra,
    ])
    return out_config.with_suffix(".manifest.json")


def _export(tmp_path: Path, manifest: Path, out: str = "export") -> zarr.Group:
    out_dir = tmp_path / out
    assert export.main(["--manifest", str(manifest), "--merge", "--out-dir", str(out_dir)]) == 0
    merged = next((out_dir / "zarr").glob("*_merged.zarr"))
    return _open(merged)


def _exported_boxes(merged: zarr.Group) -> np.ndarray:
    return np.asarray(merged[merged.attrs["training_export"]["canonical_label_path"]]["bbox_norm_coords"][:])


def _run_boxes(store: Path, run: str) -> np.ndarray:
    return np.asarray(_open(store)[f"refined_detect_runs/{run}/instances/bbox_norm_coords"][:])


# --------------------------------------------------------------------------
# the named run


def test_a_selector_ineligible_approved_run_is_named_exported_and_recorded(
    tmp_path: Path, capsys
) -> None:
    first = _recovered_store(tmp_path, capsys, "rec_a")
    second = _recovered_store(tmp_path, capsys, "rec_b")
    # Without the option the stores are refused, as before: nothing selects a run.
    with pytest.raises(ValueError, match=NO_SURFACE):
        _prepare(tmp_path, [first, second], out="unnamed")

    manifest_path = _prepare(tmp_path, [first, second], "--refined-run", ANCHOR_RUN)

    manifest = json.loads(manifest_path.read_text())
    assert manifest["set_id"] == "detect_trial_v001" and "registry_path" not in manifest
    assert manifest[BOX_SOURCE_SELECTION_KEY] == {
        "refined_run": ANCHOR_RUN, "stores_without_run": "refused", "skipped_stores": [],
    }
    assert manifest["query_filter"]["refined_run"] == ANCHOR_RUN
    assert manifest["invocation"]["args"]["refined_run"] == ANCHOR_RUN
    for dataset, store in zip(manifest["datasets"], (first, second), strict=True):
        assert dataset["zarr_path"] == str(store)
        assert dataset["bbox_array_path"] == (
            f"refined_detect_runs/{ANCHOR_RUN}/instances/bbox_norm_coords"
        )
        record = dataset[BOX_SOURCE_KEY]
        status = _open(store)[f"refined_detect_runs/{ANCHOR_RUN}"].attrs["detect_review_status"]
        receipt = status["selector_ineligible_candidate_receipt"]
        assert (record["selection"], record["refined_run"]) == ("named_refined_run", ANCHOR_RUN)
        assert record["selector_eligible"] is False
        assert record["review"] == {
            "state": "approved", "method": "algorithmic", "intended_use": "training",
            "review_basis": REVIEW_BASIS_DERIVED_FROM_KEYPOINTS, "reviewer": "tester",
            "timestamp_utc": status["timestamp_utc"],
            "authority_scope": "selector_ineligible_training_candidate",
            "notes": recovered.NOTES,
        }
        assert record["candidate_receipt"]["status"] == "complete"
        assert record["frame_decision"] == {
            "path": f"{DETECT_FRAME_DECISION_FAMILY}/{ANCHOR_RUN}",
            "digest": receipt["frame_decision_digest"],
            "frame_count": 4, "positive_frame_count": 4, "negative_frame_count": 0,
        }
        # A review-basis run: its boxes are the ones acceptance recorded.
        assert record["boxes"] == status["review_basis_evidence"]["boxes_at_acceptance"]
        assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE
        assert record["box_binding"]["bound_by"] == "acceptance"
        rule = record["box_rule"]
        assert (rule["record"], rule["anchor"]) == ("source_keypoint_anchor", "swim_bladder")
        assert rule["size_rule"] == anchor_seed.SIZE_RULE
        assert rule["source_refined_run"] == f"refined_detect_runs/{BOXES_RUN}"

    merged = _export(tmp_path, manifest_path)

    # The set holds the named run's boxes, source after source, and says so.
    expected = np.concatenate([_run_boxes(first, ANCHOR_RUN), _run_boxes(second, ANCHOR_RUN)])
    assert _exported_boxes(merged).tobytes() == expected.astype(_exported_boxes(merged).dtype).tobytes()
    training_export = merged.attrs["training_export"]
    declared = training_export[BOX_SOURCES_KEY]
    assert declared["schema_id"] == "palette.detect_training_box_sources"
    assert [source["source_index"] for source in declared["sources"]] == [0, 1]
    assert [source["dataset_id"] for source in declared["sources"]] == training_export["source_dataset_ids"]
    for source, dataset in zip(declared["sources"], manifest["datasets"], strict=True):
        assert {key: source[key] for key in dataset[BOX_SOURCE_KEY]} == dataset[BOX_SOURCE_KEY]


def test_the_named_run_is_the_one_exported_when_a_store_holds_two_approved_runs(
    tmp_path: Path, capsys
) -> None:
    store = _recovered_store(tmp_path, capsys)
    reviewed, moved = _run_boxes(store, BOXES_RUN), _run_boxes(store, ANCHOR_RUN)
    assert reviewed.tobytes() != moved.tobytes()
    # The reviewed box of the fish at the dish edge runs off the left of the
    # frame. It is a recovered box as reviewed, and it is admitted; the crop
    # gate's rule that a whole box lies on the frame is the one table check
    # the recovered path leaves out.
    assert reviewed[3, 0] - reviewed[3, 2] / 2 < 0 < reviewed[3, 0]
    root = _open(store)
    frames = read_training_base_frames(root).frame_count
    run_group = root[f"refined_detect_runs/{BOXES_RUN}"]
    assert read_reviewed_box_table(run_group, frame_count=frames, boxes_inside_frame=False)[0].size == 4
    with pytest.raises(TrainingDatasetCompositionError, match="finite, positive, and contained"):
        read_reviewed_box_table(run_group, frame_count=frames, boxes_inside_frame=True)

    exported = {}
    for run in (BOXES_RUN, ANCHOR_RUN):
        manifest_path = _prepare(tmp_path, [store], "--refined-run", run, out=f"set_{run}")
        merged = _export(tmp_path, manifest_path, out=f"export_{run}")
        exported[run] = _exported_boxes(merged)
        source = merged.attrs["training_export"][BOX_SOURCES_KEY]["sources"][0]
        assert source["refined_run"] == run

    assert exported[BOXES_RUN].tobytes() == reviewed.astype(exported[BOXES_RUN].dtype).tobytes()
    assert exported[ANCHOR_RUN].tobytes() == moved.astype(exported[ANCHOR_RUN].dtype).tobytes()
    assert exported[BOXES_RUN].tobytes() != exported[ANCHOR_RUN].tobytes()
    # The recovered boxes say where they come from instead of a placement rule.
    rule = json.loads(
        (tmp_path / f"set_{BOXES_RUN}" / "trial_v001.manifest.json").read_text()
    )["datasets"][0][BOX_SOURCE_KEY]["box_rule"]
    assert (rule["record"], rule["boxes_changed"]) == ("source_recovered_boxes", False)


def test_a_run_reviewed_on_a_sampled_training_base_is_admitted_by_the_crop_gates_validator(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    run = chain_fixtures.REFINED_RUN
    # Seeded and not yet reviewed: it carries no approval.
    with pytest.raises(ValueError, match="carries no review status"):
        _prepare(tmp_path, [store], "--refined-run", run, out="unreviewed")
    chain_fixtures._review_and_accept(store, monkeypatch)
    capsys.readouterr()
    # Reviewed and accepted, and still not selected: the default route has no run.
    with pytest.raises(ValueError, match=NO_SURFACE):
        _prepare(tmp_path, [store], out="unnamed")

    manifest_path = _prepare(tmp_path, [store], "--refined-run", run)

    record = json.loads(manifest_path.read_text())["datasets"][0][BOX_SOURCE_KEY]
    assert record["review"]["method"] == "manual" and "review_basis" not in record["review"]
    # Accepted after a review session: the acceptance bound the boxes.
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE
    assert record["box_binding"]["bound_by"] == "acceptance"
    assert record["source_detect_run"] == chain_fixtures.DETECT_RUN
    assert "box_rule" not in record
    merged = _export(tmp_path, manifest_path)
    exported = _exported_boxes(merged)
    assert exported.tobytes() == _run_boxes(store, run).astype(exported.dtype).tobytes()
    assert merged.attrs["training_export"][BOX_SOURCES_KEY]["sources"][0]["refined_run"] == run

    # The detector run the review was made from is checked too: once a
    # selector names it, the candidate acceptance no longer stands.
    _open(store, "r+")["detect_runs"].attrs["latest"] = chain_fixtures.DETECT_RUN
    with pytest.raises(ValueError, match="conflicts with a parent selector"):
        _prepare(tmp_path, [store], "--refined-run", run, out="detector_selected")
    assert not (tmp_path / "detector_selected").exists()


def test_boxes_placed_on_keypoints_of_a_sampled_training_base_are_admitted(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # The store of the keypoint-anchor tests: a reviewed box run, crops cut
    # from it, and an approved keypoint run labelled on those crops.
    store, _ = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)
    scratch = tmp_path / "job"
    scratch.mkdir()
    add_sampled_images_full_crops_to_training_store(
        training_zarr=store, run_id=chain_fixtures.CROP_RUN,
        refined_run_id=chain_fixtures.REFINED_RUN, scratch_root=scratch,
        roi_size_wh=(16, 16),
    )
    root = _open(store, "r+")
    root.attrs["sampled_training_base_publication"] = {"publication_status": "complete"}
    points = np.full((3, len(anchor_fixtures.LABELS), 2), 1.0, dtype=np.float64)
    points[:, 0, :] = np.asarray(anchor_fixtures.SWIM_BLADDER_IN_CROP, dtype=np.float64)
    keypoint_fixtures._add_run(
        root, anchor_fixtures.KEYPOINTS_RUN, crop=chain_fixtures.CROP_RUN,
        skeleton=anchor_fixtures.SKELETON, labels=anchor_fixtures.LABELS, state="approved",
        usable=(True, True, True), points=points,
    )
    run = anchor_fixtures.NEW_RUN
    anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, keypoints_run=anchor_fixtures.KEYPOINTS_RUN, anchor="swim_bladder",
        run_name=run, apply=True,
    )
    assert accept_detect_review.main([
        str(store), "--refined-run", run, "--strict", "--state", "approved",
        "--method", "algorithmic", "--intended-use", "training", "--reviewer", "tester",
        "--notes", "Accepted on the user's decision.",
        "--review-basis", REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
        "--selector-ineligible-candidate", "--json",
    ]) == 0
    capsys.readouterr()
    # The run has no detector row of its own; the review it was placed from has.
    assert "source_detect_run" not in _open(store)[f"refined_detect_runs/{run}"].attrs

    manifest_path = _prepare(tmp_path, [store], "--refined-run", run)

    record = json.loads(manifest_path.read_text())["datasets"][0][BOX_SOURCE_KEY]
    rule = record["box_rule"]
    assert (rule["record"], rule["anchor"]) == ("source_keypoint_anchor", "swim_bladder")
    assert rule["keypoints_run"] == f"refined_keypoints_runs/{anchor_fixtures.KEYPOINTS_RUN}"
    assert rule["source_refined_run"] == f"refined_detect_runs/{chain_fixtures.REFINED_RUN}"
    merged = _export(tmp_path, manifest_path)
    exported = _exported_boxes(merged)
    assert exported.tobytes() == _run_boxes(store, run).astype(exported.dtype).tobytes()
    assert exported.tobytes() != (
        _run_boxes(store, chain_fixtures.REFINED_RUN).astype(exported.dtype).tobytes()
    )


# --------------------------------------------------------------------------
# refusals in the preflight


def test_an_unapproved_named_run_is_refused(tmp_path: Path, capsys) -> None:
    store = _recovered_store(tmp_path, capsys, accept_anchor=False)

    with pytest.raises(ValueError, match=f"{ANCHOR_RUN} carries no review status") as refused:
        _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)
    assert str(store) in str(refused.value)

    # A status that is not an approval for training is refused as well.
    root = _open(store, "r+")
    run = root[f"refined_detect_runs/{BOXES_RUN}"]
    approved = dict(run.attrs["detect_review_status"])
    for change in (
        {"state": "needs_review"},
        {"intended_use": "full_recording"},
        {"intended_use": "analysis_and_training"},
    ):
        run.attrs["detect_review_status"] = {**approved, **change}
        with pytest.raises(ValueError, match="is not approved for training"):
            _prepare(tmp_path, [store], "--refined-run", BOXES_RUN)
    assert not (tmp_path / "set").exists()


def test_a_store_without_the_named_run_is_refused_by_name(tmp_path: Path, capsys) -> None:
    complete = _recovered_store(tmp_path, capsys, "rec_a")
    without = _recovered_store(tmp_path, capsys, "rec_b", anchor=False)

    with pytest.raises(ValueError) as refused:
        _prepare(tmp_path, [complete, without], "--refined-run", ANCHOR_RUN)

    message = str(refused.value)
    assert str(without) in message and f"refined_detect_runs/{ANCHOR_RUN} is not in the store" in message
    assert BOXES_RUN in message and "--skip-stores-without-refined-run" in message
    assert not (tmp_path / "set").exists()


def test_the_skip_option_leaves_the_store_out_and_lists_it(tmp_path: Path, capsys) -> None:
    complete = _recovered_store(tmp_path, capsys, "rec_a")
    without = _recovered_store(tmp_path, capsys, "rec_b", anchor=False)

    manifest_path = _prepare(
        tmp_path, [complete, without], "--refined-run", ANCHOR_RUN,
        "--skip-stores-without-refined-run",
    )

    printed = capsys.readouterr().out
    assert f"{without.name}: refined run '{ANCHOR_RUN}' not in the store" in printed
    manifest = json.loads(manifest_path.read_text())
    assert [dataset["zarr_path"] for dataset in manifest["datasets"]] == [str(complete)]
    assert manifest[BOX_SOURCE_SELECTION_KEY] == {
        "refined_run": ANCHOR_RUN, "stores_without_run": "skipped",
        "skipped_stores": [str(without)],
    }
    # The store left out contributes nothing, least of all its other run.
    merged = _export(tmp_path, manifest_path)
    exported = _exported_boxes(merged)
    assert exported.tobytes() == _run_boxes(complete, ANCHOR_RUN).astype(exported.dtype).tobytes()
    assert merged.attrs["training_export"]["source_zarr_paths"] == [str(complete)]


def _drop_decision_run(root: zarr.Group) -> None:
    del root[f"{DETECT_FRAME_DECISION_FAMILY}/{ANCHOR_RUN}"]


def _select_the_run(root: zarr.Group) -> None:
    root["refined_detect_runs"].attrs["latest"] = ANCHOR_RUN


def _unfinished_receipt(root: zarr.Group) -> None:
    run = root[f"refined_detect_runs/{ANCHOR_RUN}"]
    status = dict(run.attrs["detect_review_status"])
    status["selector_ineligible_candidate_receipt"] = {
        **status["selector_ineligible_candidate_receipt"], "status": "would_finalize",
    }
    run.attrs["detect_review_status"] = status


def _approval_without_receipt(root: zarr.Group) -> None:
    root[f"refined_detect_runs/{ANCHOR_RUN}"].attrs["detect_review_status"] = {
        "state": "approved", "intended_use": "training", "method": "manual", "reviewer": "x",
    }


def _edit_anchor_status(root: zarr.Group, **changes) -> None:
    run = root[f"refined_detect_runs/{ANCHOR_RUN}"]
    run.attrs["detect_review_status"] = {**dict(run.attrs["detect_review_status"]), **changes}


def _scope_without_receipt(root: zarr.Group) -> None:
    run = root[f"refined_detect_runs/{ANCHOR_RUN}"]
    status = dict(run.attrs["detect_review_status"])
    del status["selector_ineligible_candidate_receipt"]
    run.attrs["detect_review_status"] = status


def _approval_not_deferred(root: zarr.Group) -> None:
    _edit_anchor_status(root, authoritative_approval={"status": "ok", "run": ANCHOR_RUN})


def _receipt_flag_not_boolean(root: zarr.Group) -> None:
    run = root[f"refined_detect_runs/{ANCHOR_RUN}"]
    status = dict(run.attrs["detect_review_status"])
    status["selector_ineligible_candidate_receipt"] = {
        **status["selector_ineligible_candidate_receipt"],
        "frame_decision_would_materialize": "true",
    }
    run.attrs["detect_review_status"] = status


def _store_made_selectable(root: zarr.Group) -> None:
    root.attrs["stage_selector_eligible"] = True


def _store_purpose_analysis(root: zarr.Group) -> None:
    root.attrs["zarr_purpose"] = "analysis"


def _boxes_at_acceptance_rewritten(root: zarr.Group) -> None:
    run = root[f"refined_detect_runs/{ANCHOR_RUN}"]
    status = dict(run.attrs["detect_review_status"])
    evidence = dict(status["review_basis_evidence"])
    evidence["boxes_at_acceptance"] = {
        **evidence["boxes_at_acceptance"], "bbox_norm_coords_sha256": "0" * 64,
    }
    status["review_basis_evidence"] = evidence
    run.attrs["detect_review_status"] = status


def _move_a_box(root: zarr.Group) -> None:
    boxes = root[f"refined_detect_runs/{ANCHOR_RUN}/instances/bbox_norm_coords"]
    row = np.asarray(boxes[0])
    row[0] += 0.01
    boxes[0] = row


def _binding_removed(root: zarr.Group) -> None:
    del root[f"refined_detect_runs/{ANCHOR_RUN}"].attrs[BOX_BINDING_ATTR]


def _mark_running(root: zarr.Group) -> None:
    root[f"refined_detect_runs/{ANCHOR_RUN}"].attrs["palette_run_completion_status"] = "running"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_drop_decision_run, "receipt is stale or malformed"),
        (_select_the_run, "conflicts with a parent selector"),
        (_unfinished_receipt, "receipt is stale or malformed"),
        (_approval_without_receipt, "was not accepted as a training candidate"),
        (_scope_without_receipt, "lacks its candidate receipt"),
        (_approval_not_deferred, "must defer authoritative selection"),
        (_receipt_flag_not_boolean, "must be boolean"),
        (_store_made_selectable, "must remain ineligible"),
        (_store_purpose_analysis, "zarr_purpose is 'analysis'"),
        (_move_a_box, "boxes are not the boxes bound to its approval: 1 of 4 rows differ"),
        (_boxes_at_acceptance_rewritten, "box binding was made for another review"),
        # The status says the approval was made with a binding: a basis run
        # is refused without it, although its basis still holds.
        (_binding_removed, "records that the approval was made with a box binding"),
        (_mark_running, "is not marked complete"),
    ],
)
def test_an_acceptance_that_no_longer_matches_the_store_is_refused(
    tmp_path: Path, capsys, change, reason: str
) -> None:
    store = _recovered_store(tmp_path, capsys)
    change(_open(store, "r+"))

    with pytest.raises(ValueError, match=reason):
        _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)
    assert not (tmp_path / "set").exists()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_move_a_box, "not the boxes its tool placed"),
        (_boxes_at_acceptance_rewritten, "not the boxes recorded when it was accepted"),
    ],
)
def test_a_basis_run_accepted_before_box_bindings_is_held_to_its_status_evidence(
    tmp_path: Path, capsys, change, reason: str
) -> None:
    # No binding and nothing about one in the status: the basis evidence in
    # the status is what binds the boxes, and the run is admitted on it.
    store = _recovered_store(tmp_path, capsys, before_box_bindings=True)
    manifest_path = _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN, out="before")
    record = json.loads(manifest_path.read_text())["datasets"][0][BOX_SOURCE_KEY]
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE
    assert "box_binding" not in record

    change(_open(store, "r+"))

    with pytest.raises(ValueError, match=reason):
        _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)
    assert not (tmp_path / "set").exists()


# --------------------------------------------------------------------------
# the box table of a run on a recovered store


def _set_box(values: list[float]):
    def _change(root: zarr.Group) -> None:
        root[f"refined_detect_runs/{ANCHOR_RUN}/instances/bbox_norm_coords"][1] = np.asarray(values)

    return _change


def _repeat_a_key(root: zarr.Group) -> None:
    keys = root[f"refined_detect_runs/{ANCHOR_RUN}/instances/instance_key"]
    keys[1] = np.asarray(keys[0])


def _swap_two_rows_of_one_frame(root: zarr.Group) -> None:
    # Rows 1 and 2 put on one frame with their keys in descending order.
    instances = root[f"refined_detect_runs/{ANCHOR_RUN}/instances"]
    keys = np.asarray(instances["instance_key"][:])
    low, high = sorted((int(keys[1]), int(keys[2])))
    instances["instance_key"][1], instances["instance_key"][2] = np.uint64(high), np.uint64(low)
    instances["frame_indices"][2] = np.asarray(instances["frame_indices"][1])


def _frame_outside_the_base(root: zarr.Group) -> None:
    root[f"refined_detect_runs/{ANCHOR_RUN}/instances/frame_indices"][3] = 9


BOX_VALUES = "finite, with positive width and height and every value in \\[0, 1\\]"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        # The reviewer's box: centre off the frame, negative width.
        (_set_box([1.5, 0.5, -0.1, 0.1]), BOX_VALUES),
        (_set_box([0.5, 0.5, 0.0, 0.1]), BOX_VALUES),
        (_set_box([0.5, 1.2, 0.1, 0.1]), BOX_VALUES),
        (_set_box([0.5, 0.5, 0.1, float("nan")]), BOX_VALUES),
        (_repeat_a_key, "instance_key values must be unique"),
        (_swap_two_rows_of_one_frame, "sorted by frame_indices then instance_key"),
        (_frame_outside_the_base, "outside the sampled training frame axis"),
    ],
)
def test_a_box_table_that_is_not_a_reviewed_table_is_refused_on_a_recovered_store(
    tmp_path: Path, monkeypatch, capsys, change, reason: str
) -> None:
    # Accepted after a review session, so no review basis compares the boxes
    # with what a tool wrote. The table checks come before the box binding
    # and are what refuses these.
    store = _session_reviewed_recovered_store(tmp_path, monkeypatch, capsys)
    manifest_path = _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN, out="before")
    record = json.loads(manifest_path.read_text())["datasets"][0][BOX_SOURCE_KEY]
    assert "review_basis" not in record["review"]
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE

    change(_open(store, "r+"))

    with pytest.raises(ValueError, match=reason):
        _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)
    assert not (tmp_path / "set").exists()
    # The export of the manifest made before the change refuses it as well.
    _refused_at_export(tmp_path, manifest_path, reason)


def test_a_box_moved_after_a_session_approval_is_refused(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The gap the first version of this route had, closed by the box binding.

    A valid box moved after approval leaves the frame decisions and the
    counts as they were, so the receipt still matches the store. The box
    binding written at acceptance does not.
    """

    store = _session_reviewed_recovered_store(tmp_path, monkeypatch, capsys)
    before = _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN, out="before")
    record = json.loads(before.read_text())["datasets"][0][BOX_SOURCE_KEY]
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE

    _move_a_box(_open(store, "r+"))

    with pytest.raises(ValueError, match="boxes are not the boxes bound to its approval: 1 of 4 rows differ"):
        _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN, out="after")
    assert not (tmp_path / "after").exists()
    _refused_at_export(tmp_path, before, "1 of 4 rows differ")


def test_a_session_approval_without_a_box_binding_is_refused(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # The state of every run accepted after a review session before
    # acceptance recorded the boxes: nothing says which boxes were approved.
    store = _session_reviewed_recovered_store(
        tmp_path, monkeypatch, capsys, before_box_bindings=True
    )
    anchor = _open(store)[f"refined_detect_runs/{ANCHOR_RUN}"]
    assert BOX_BINDING_ATTR not in anchor.attrs
    assert BOX_BINDING_STATUS_KEY not in anchor.attrs["detect_review_status"]

    with pytest.raises(ValueError, match="carries no box binding") as refused:
        _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)

    # A recovered store has no crop run to add a binding from, and the
    # refusal says so instead of naming the crop-run tool.
    message = str(refused.value)
    assert (
        "The store holds no crop run cut from this run: accept it again with "
        "accept_detect_review, which records the boxes."
    ) in message
    assert "bind_detect_review_boxes_from_crop_run" not in message
    assert not (tmp_path / "set").exists()

    # Accepted again, the run is bound and admitted.
    code, out = recovered._accept(store, ANCHOR_RUN, basis=None, method="manual", capsys=capsys)
    assert code == 0, out
    capsys.readouterr()
    manifest_path = _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)
    record = json.loads(manifest_path.read_text())["datasets"][0][BOX_SOURCE_KEY]
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE


# --------------------------------------------------------------------------
# only a reviewed training candidate can be named


def _marker(value):
    def _change(root: zarr.Group) -> None:
        root[f"refined_detect_runs/{ANCHOR_RUN}"].attrs["stage_selector_eligible"] = value

    return _change


def _marker_deleted(root: zarr.Group) -> None:
    del root[f"refined_detect_runs/{ANCHOR_RUN}"].attrs["stage_selector_eligible"]


def _selectable_with_a_hand_written_approval(root: zarr.Group) -> None:
    _marker_deleted(root)
    _approval_without_receipt(root)


def _selectable_and_superseded(root: zarr.Group) -> None:
    # Another run is the one the selectors choose.
    _marker(True)(root)
    root["refined_detect_runs"].attrs["latest"] = BOXES_RUN


def _selectable_with_an_edited_box(root: zarr.Group) -> None:
    _marker(True)(root)
    _move_a_box(root)


def _selectable_on_an_analysis_store(root: zarr.Group) -> None:
    _marker_deleted(root)
    root.attrs["zarr_purpose"] = "analysis"
    _edit_anchor_status(root, intended_use="analysis_and_training")


@pytest.mark.parametrize(
    ("change", "marker"),
    [
        (_marker_deleted, "'missing'"),
        (_marker(True), "True"),
        (_marker("false"), "'false'"),
        (_marker(0), "0"),
        (_selectable_with_a_hand_written_approval, "'missing'"),
        (_selectable_and_superseded, "True"),
        (_selectable_with_an_edited_box, "True"),
        (_selectable_on_an_analysis_store, "'missing'"),
    ],
)
def test_a_run_the_selectors_may_choose_cannot_be_named(
    tmp_path: Path, capsys, change, marker: str
) -> None:
    store = _recovered_store(tmp_path, capsys)
    change(_open(store, "r+"))

    with pytest.raises(ValueError) as refused:
        _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)

    message = str(refused.value)
    assert f"{store}: refined_detect_runs/{ANCHOR_RUN} is not a selector-ineligible training candidate" in message
    assert f"stage_selector_eligible is {marker}, not false" in message
    assert "exported by the default route, without --refined-run" in message
    assert not (tmp_path / "set").exists()


def test_the_run_a_stores_selectors_choose_goes_through_the_default_route_only(
    tmp_path: Path, capsys
) -> None:
    store = tmp_path / "selected.zarr"
    smoke_fixtures._create_minimal_detect_zarr(store, include_crop=False)
    base = [str(store), "--base-config", str(_base_config(tmp_path))]

    with pytest.raises(ValueError, match="is not a selector-ineligible training candidate"):
        prepare_detect_training.main([
            *base, "--refined-run", "refined_detect_smoke_001",
            "--out-config", str(tmp_path / "named" / "plain.yaml"),
        ])
    assert not (tmp_path / "named").exists()

    prepare_detect_training.main([*base, "--out-config", str(tmp_path / "set" / "plain.yaml")])
    assert (tmp_path / "set" / "plain.manifest.json").is_file()
    capsys.readouterr()


def test_the_options_that_do_not_go_together_are_refused(tmp_path: Path, capsys) -> None:
    store = _recovered_store(tmp_path, capsys)
    base = [str(store), "--base-config", str(_base_config(tmp_path))]
    out = ["--out-config", str(tmp_path / "set" / "trial.yaml")]
    for argv in (
        [*base, *out, "--refined-run", ANCHOR_RUN, "--allow-unapproved"],
        [*base, *out, "--refined-run", ANCHOR_RUN, "--source-type", "detect"],
        [*base, *out, "--skip-stores-without-refined-run"],
        [*base, *out, "--no-registry", "--register"],
        [*base, *out, "--no-registry", "--registry", str(tmp_path / "r.sqlite")],
        # A set name without a registry needs its version and its output stated.
        [*base, "--no-registry", "--set-name", "trial"],
        [*base, "--no-registry", "--set-name", "trial", "--set-version", "1"],
    ):
        with pytest.raises(SystemExit):
            prepare_detect_training.main(argv)
    capsys.readouterr()
    assert not (tmp_path / "set").exists()


# --------------------------------------------------------------------------
# the export checks the manifest's record against the store


def _edit_status(store: Path, run: str, **changes) -> None:
    group = _open(store, "r+")[f"refined_detect_runs/{run}"]
    group.attrs["detect_review_status"] = {**dict(group.attrs["detect_review_status"]), **changes}
    refresh_recovered_store_metadata(store)


def _refused_at_export(tmp_path: Path, manifest: Path, match: str) -> None:
    for extra in ((), ("--dry-run",)):
        with pytest.raises(NamedRefinedRunError, match=match):
            export.main([
                "--manifest", str(manifest), "--merge", "--out-dir", str(tmp_path / "export"),
                *extra,
            ])
    assert not (tmp_path / "export").exists()


def test_a_review_changed_after_the_manifest_was_made_is_refused_at_export(
    tmp_path: Path, capsys
) -> None:
    store = _recovered_store(tmp_path, capsys)
    manifest_path = _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)

    # The review is withdrawn.
    _edit_status(store, ANCHOR_RUN, state="needs_review")
    _refused_at_export(tmp_path, manifest_path, "is not approved for training")
    # The review is approved again by someone else: still approved, not the same review.
    _edit_status(store, ANCHOR_RUN, state="approved", reviewer="someone_else")
    _refused_at_export(tmp_path, manifest_path, "box binding was made for another review")


def test_frame_decisions_or_boxes_changed_after_the_manifest_are_refused_at_export(
    tmp_path: Path, capsys
) -> None:
    edited = _recovered_store(tmp_path, capsys, "rec_a")
    undecided = _recovered_store(tmp_path, capsys, "rec_b")
    manifests = {
        store: _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN, out=f"set_{store.stem}")
        for store in (edited, undecided)
    }

    _move_a_box(_open(edited, "r+"))
    _refused_at_export(tmp_path, manifests[edited], "1 of 4 rows differ")
    _drop_decision_run(_open(undecided, "r+"))
    _refused_at_export(tmp_path, manifests[undecided], "receipt is stale or malformed")


def test_a_manifest_whose_record_was_edited_by_hand_is_refused_at_export(
    tmp_path: Path, capsys
) -> None:
    first = _recovered_store(tmp_path, capsys, "rec_a")
    second = _recovered_store(tmp_path, capsys, "rec_b")
    manifest_path = _prepare(tmp_path, [first, second], "--refined-run", ANCHOR_RUN)
    original = json.loads(manifest_path.read_text())

    def _rewrite(edit) -> Path:
        payload = json.loads(json.dumps(original))
        edit(payload)
        path = manifest_path.with_name("edited.manifest.json")
        path.write_text(json.dumps(payload, indent=2))
        return path

    # The box array is pointed at the other approved run; the record still names the first.
    def _other_run(payload) -> None:
        payload["datasets"][0]["bbox_array_path"] = (
            f"refined_detect_runs/{BOXES_RUN}/instances/bbox_norm_coords"
        )

    _refused_at_export(tmp_path, _rewrite(_other_run), "does not describe the box array")

    # The other label arrays are pointed at the other run.
    def _other_labels(payload) -> None:
        payload["datasets"][0]["detection_source_path"] = f"refined_detect_runs/{BOXES_RUN}/instances"

    _refused_at_export(tmp_path, _rewrite(_other_labels), "does not describe the box array")

    # A crop run is named: the export would take the boxes' frames from it.
    def _a_crop_run(payload) -> None:
        payload["datasets"][0]["crop_run"] = "crop_of_another_review"

    _refused_at_export(tmp_path, _rewrite(_a_crop_run), "does not describe the box array")

    # The manifest's own statement of the run it named says another run, or is gone.
    def _other_selection(payload) -> None:
        payload[BOX_SOURCE_SELECTION_KEY]["refined_run"] = BOXES_RUN

    _refused_at_export(
        tmp_path, _rewrite(_other_selection),
        f"names '{BOXES_RUN}' and this dataset's record names '{ANCHOR_RUN}'",
    )

    def _no_selection(payload) -> None:
        del payload[BOX_SOURCE_SELECTION_KEY]

    _refused_at_export(tmp_path, _rewrite(_no_selection), "names None and this dataset's record")

    # Every record is removed and the manifest still says a run was named.
    def _records_only(payload) -> None:
        for dataset in payload["datasets"]:
            del dataset[BOX_SOURCE_KEY]

    _refused_at_export(tmp_path, _rewrite(_records_only), "records none for this one")

    # The record claims a person reviewed the frames.
    def _other_review(payload) -> None:
        payload["datasets"][0][BOX_SOURCE_KEY]["review"]["method"] = "manual"

    _refused_at_export(tmp_path, _rewrite(_other_review), r"differs in \['review'\]")

    # One store's record is removed, so its boxes would enter the set undeclared.
    def _drop_record(payload) -> None:
        del payload["datasets"][1][BOX_SOURCE_KEY]

    _refused_at_export(tmp_path, _rewrite(_drop_record), "records none for this one")


def test_a_named_run_set_split_by_recording_records_the_split_and_the_box_sources(
    tmp_path: Path, capsys
) -> None:
    # Each store in its recording's folder, which is what names the recording.
    stores = []
    for name in ("rec_a", "rec_b"):
        folder = tmp_path / "recordings" / name / "zarr"
        folder.mkdir(parents=True)
        stores.append(_recovered_store(folder, capsys, name))
    manifest_path = _prepare(tmp_path, stores, "--refined-run", ANCHOR_RUN)
    by_recording = ["--split-strategy", "by_recording", "--val-recording", "rec_b"]

    out_dir = tmp_path / "export"
    assert export.main(
        ["--manifest", str(manifest_path), "--merge", "--out-dir", str(out_dir), *by_recording]
    ) == 0

    merged = _open(next((out_dir / "zarr").glob("*_merged.zarr")))
    training_export = merged.attrs["training_export"]
    # Both records, each as its own route writes it.
    split = training_export["split"]
    assert split["strategy"] == "by_recording"
    assert (split["train_recordings"], split["val_recordings"]) == (["rec_a"], ["rec_b"])
    assert np.asarray(merged["splits/train_indices"][:]).tolist() == [0, 1, 2, 3]
    assert np.asarray(merged["splits/val_indices"][:]).tolist() == [4, 5, 6, 7]
    sources = training_export[BOX_SOURCES_KEY]["sources"]
    assert [source["refined_run"] for source in sources] == [ANCHOR_RUN, ANCHOR_RUN]
    assert [source["dataset_id"] for source in sources] == training_export["source_dataset_ids"]
    expected = np.concatenate([_run_boxes(store, ANCHOR_RUN) for store in stores])
    exported = _exported_boxes(merged)
    assert exported.tobytes() == expected.astype(exported.dtype).tobytes()

    # The named run is admitted again whichever way the set is split.
    _move_a_box(_open(stores[1], "r+"))
    for extra in ((), ("--dry-run",)):
        with pytest.raises(NamedRefinedRunError, match="1 of 4 rows differ"):
            export.main([
                "--manifest", str(manifest_path), "--merge", "--out-dir", str(tmp_path / "again"),
                *by_recording, *extra,
            ])
    assert not (tmp_path / "again").exists()
    capsys.readouterr()


def test_the_copy_export_refuses_a_manifest_that_names_its_run(tmp_path: Path, capsys) -> None:
    store = _recovered_store(tmp_path, capsys)
    manifest_path = _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)

    # Without --merge the exporter copies each store and checks nothing.
    with pytest.raises(NamedRefinedRunError, match="export it with --merge"):
        export.main(["--manifest", str(manifest_path), "--out-dir", str(tmp_path / "export")])
    assert not (tmp_path / "export").exists()


def test_the_record_adds_nothing_to_what_the_export_read_from_its_sources(
    tmp_path: Path, capsys
) -> None:
    store = _recovered_store(tmp_path, capsys)
    manifest_path = _prepare(tmp_path, [store], "--refined-run", ANCHOR_RUN)
    # A manifest with every trace of the named run removed is a manifest of
    # the default route as far as the export can tell: it is exported with no
    # check, as before, and its set does not say where its boxes come from.
    stripped = json.loads(manifest_path.read_text())
    del stripped["datasets"][0][BOX_SOURCE_KEY]
    del stripped[BOX_SOURCE_SELECTION_KEY]
    stripped_path = manifest_path.with_name("stripped.manifest.json")
    stripped_path.write_text(json.dumps(stripped, indent=2))

    with_record = _export(tmp_path, manifest_path, out="export_with").attrs["training_export"]
    without = _export(tmp_path, stripped_path, out="export_without").attrs["training_export"]

    def _digests(training_export: dict) -> dict:
        digests = json.loads(json.dumps(training_export[SOURCE_RUN_DIGESTS_KEY]))
        digests.pop("taken", None)
        return digests

    assert BOX_SOURCES_KEY in with_record and BOX_SOURCES_KEY not in without
    assert _digests(with_record) == _digests(without)
    assert set(with_record) - set(without) == {BOX_SOURCES_KEY}


# --------------------------------------------------------------------------
# the route without the option


def test_the_selector_route_writes_no_box_source_and_no_new_invocation_fields(
    tmp_path: Path, capsys
) -> None:
    store = tmp_path / "selected.zarr"
    smoke_fixtures._create_minimal_detect_zarr(store, include_crop=False)
    out_config = tmp_path / "set" / "plain.yaml"

    prepare_detect_training.main([
        str(store), "--base-config", str(_base_config(tmp_path)), "--out-config", str(out_config),
    ])

    manifest = json.loads(out_config.with_suffix(".manifest.json").read_text())
    assert BOX_SOURCE_SELECTION_KEY not in manifest
    assert BOX_SOURCE_KEY not in manifest["datasets"][0]
    assert "refined_run" not in manifest["query_filter"]
    assert not {"no_registry", "refined_run", "skip_stores_without_refined_run"} & set(
        manifest["invocation"]["args"]
    )
    assert manifest["datasets"][0]["bbox_array_path"] == (
        "refined_detect_runs/refined_detect_smoke_001/instances/bbox_norm_coords"
    )
    assert yaml.safe_load(out_config.read_text())["datasets"]["selected"]["zarr_path"] == str(store)


class _Node:
    def __init__(self, attrs: dict, members: dict | None = None) -> None:
        self.attrs, self._members = attrs, members or {}

    def __contains__(self, path: str) -> bool:
        return path in self._members

    def __getitem__(self, path: str) -> "_Node":
        return self._members[path]


def test_an_anchor_record_added_to_the_table_is_followed_like_the_keypoint_anchor(
    monkeypatch,
) -> None:
    reviewed = _Node({"source_detect_run": "detect_v1"})
    root = _Node({}, {"refined_detect_runs/reviewed_v1": reviewed})
    record = {
        "anchor": "swim_bladder", "size_rule": "median", "source_refined_run": "refined_detect_runs/reviewed_v1",
        "not_a_rule_field": 1,
    }
    of_a_new_tool = _Node({"source_new_anchor": record})

    # A record the table does not name is not followed.
    assert box_source._box_rule(of_a_new_tool) is None
    assert box_source._source_detect_run(root, of_a_new_tool) is None

    monkeypatch.setitem(
        box_source._ANCHOR_RECORDS, "source_new_anchor", ("anchor", "size_rule", "source_refined_run")
    )

    assert box_source._box_rule(of_a_new_tool) == {
        "record": "source_new_anchor", "anchor": "swim_bladder", "size_rule": "median",
        "source_refined_run": "refined_detect_runs/reviewed_v1",
    }
    assert box_source._source_detect_run(root, of_a_new_tool) == "detect_v1"
    # The keypoint anchor is the table's one entry today, and a run's own detector run comes first.
    assert list(box_source._ANCHOR_RECORDS)[0] == "source_keypoint_anchor"
    assert box_source._source_detect_run(root, _Node({"source_detect_run": "own", **of_a_new_tool.attrs})) == "own"


def test_admission_gives_equal_records_for_an_unchanged_run(tmp_path: Path, capsys) -> None:
    store = _recovered_store(tmp_path, capsys)

    first = admit_named_refined_detect_run(_open(store), ANCHOR_RUN, archive_path=store)
    second = admit_named_refined_detect_run(_open(store), ANCHOR_RUN, archive_path=store)

    assert first == second
    assert json.loads(json.dumps(first)) == first
    assert str(store) not in json.dumps(first)
