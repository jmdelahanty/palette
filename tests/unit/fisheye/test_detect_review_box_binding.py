"""An approval of a box run says which boxes it is an approval of.

Stores are built by the real tools: the training-store chain fixtures
(detector run, review seed, review session, acceptance, crops) and the
recovered-store fixtures. The binding is written by the real
``accept_detect_review`` and the real ``bind_detect_review_boxes_from_crop_run``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.flow import probes
from fisheye.shared.detect_review_basis import (
    REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
    REVIEW_BASIS_RECOVERED_HISTORICAL,
    written_boxes_record,
)
from fisheye.shared.detect_review_box_binding import (
    BOUND_BY_ACCEPTANCE,
    BOUND_BY_CROP_RUN_EVIDENCE,
    BOX_BINDING_ATTR,
    BOX_BINDING_SCHEMA_ID,
    BOX_BINDING_SCHEMA_VERSION,
    BOX_BINDING_STATUS_KEY,
    BoxBindingError,
    build_box_binding,
    check_box_binding,
    row_digests,
    write_box_binding_at_acceptance,
)
from fisheye.shared.zarr.detect_training_box_source import (
    BOXES_COMPARED_WITH_ACCEPTANCE,
    BOXES_COMPARED_WITH_CROP_RUN_EVIDENCE,
    NamedRefinedRunError,
    admit_named_refined_detect_run,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr import training_dataset_composition as composition
from fisheye.training.training_crop_materialization_publication import (
    add_sampled_images_full_crops_to_training_store,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import accept_detect_review
from fisheye.utils import bind_detect_review_boxes_from_crop_run as bind_tool
from fisheye.utils import seed_refined_detect_from_keypoint_anchor as anchor_seed
from fisheye.utils import seed_refined_detect_from_recovered_boxes as box_seed

from tests.unit.fisheye import test_prepare_detect_training_named_run as named_fixtures
from tests.unit.fisheye import test_recovered_training_frame_base as recovered
from tests.unit.fisheye import test_training_store_chain as chain_fixtures

RUN = chain_fixtures.REFINED_RUN
DETECT = chain_fixtures.DETECT_RUN
CROP = chain_fixtures.CROP_RUN
RUN_PATH = f"refined_detect_runs/{RUN}"
ACCEPT_AGAIN = "must be accepted again with accept_detect_review"
BINDING_REMOVED = "records that the approval was made with a box binding"


@pytest.fixture(autouse=True)
def no_registry(tmp_path: Path, monkeypatch) -> Path:
    """A registry path that must never come to exist: no step may open one."""

    guard = tmp_path / "registry_must_not_be_opened.sqlite"
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(guard))
    monkeypatch.setenv("PALETTE_DISABLE_REGISTRY_WRITES", "1")
    yield guard
    assert not guard.exists()


def _open(store: Path, mode: str = "r") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode, use_consolidated=False)


def _run(store: Path, mode: str = "r", name: str = RUN) -> zarr.Group:
    return _open(store, mode)[f"refined_detect_runs/{name}"]


def _rows(run: zarr.Group) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(run["instances/frame_indices"][:]), np.asarray(run["instances/bbox_norm_coords"][:])


def _accepted_store(
    tmp_path: Path, monkeypatch, capsys, *, before_review=None
) -> tuple[Path, dict[str, str]]:
    """A chain-built store whose box review was accepted after a review session.

    ``before_review(store)`` runs on the seeded run before it is accepted.
    """

    store, spec_path = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    if before_review is not None:
        before_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)
    capsys.readouterr()
    return store, chain_fixtures._values(store, spec_path)


def _add_crops(store: Path, tmp_path: Path, run_id: str = CROP) -> None:
    scratch = tmp_path / f"job_{run_id}"
    scratch.mkdir()
    add_sampled_images_full_crops_to_training_store(
        training_zarr=store, run_id=run_id, refined_run_id=RUN, scratch_root=scratch,
        roi_size_wh=(16, 16),
    )


def _store_accepted_before_bindings(
    tmp_path: Path, monkeypatch, capsys, *, crops: bool = True, before_review=None,
    before_crops=None,
) -> tuple[Path, dict[str, str]]:
    """A store accepted as origin/main accepts it: no box binding, nothing about one in the status.

    ``before_crops(store)`` runs between the acceptance and the crop step.
    """

    with chain_fixtures.accepting_as_before_box_bindings():
        store, values = _accepted_store(tmp_path, monkeypatch, capsys, before_review=before_review)
    run = _run(store)
    assert BOX_BINDING_ATTR not in run.attrs
    assert set(run.attrs["detect_review_status"]) == chain_fixtures.CANDIDATE_STATUS_KEYS_BEFORE_BOX_BINDINGS
    if before_crops is not None:
        before_crops(store)
    if crops:
        _add_crops(store, tmp_path)
    return store, values


def _save_in_the_review_app(
    store: Path, monkeypatch, *, row: int = 1, move: float = 0.01, reopens_review: bool = True
) -> None:
    """Open the run in the box review backend and save one frame's box, moved by ``move``.

    ``reopens_review`` false saves as the app did before a box edit put an
    approved run back to needs review: the status is left as it was.
    """

    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    if not reopens_review:
        monkeypatch.setattr(backend, "reopen_review_after_edit", lambda *_args, **_kwargs: None)
    session = backend.resolve_review_context(str(store), refined_run=RUN, include_all=True)
    shown = backend.load_frame_payload(session, row)["detections"]
    assert len(shown) == 1
    box = list(shown[0]["bbox_norm"])
    box[0] += move
    backend.apply_detection_collection(
        session, position=row,
        detections=[{"instance_key": shown[0]["instance_key"], "bbox_norm": box, "class_id": 0}],
    )


def _stored_status_text(store: Path) -> str:
    """The status as the run's metadata file holds it, key order included."""

    document = json.loads((store / RUN_PATH / "zarr.json").read_text())
    return json.dumps(document["attributes"]["detect_review_status"])


def _move_a_box(store: Path, row: int = 1, name: str = RUN) -> None:
    boxes = _run(store, "r+", name)["instances/bbox_norm_coords"]
    values = np.asarray(boxes[row])
    values[0] += 0.01
    boxes[row] = values


def _admit(store: Path, name: str = RUN) -> dict:
    return admit_named_refined_detect_run(_open(store), name, archive_path=store)


def _gate(store: Path) -> None:
    composition.validate_training_detection_review_base(
        store, detect_run_id=DETECT, refined_run_id=RUN
    )


def _files(store: Path) -> dict[str, bytes]:
    return {str(path.relative_to(store)): path.read_bytes()
            for path in sorted(store.rglob("*")) if path.is_file()}


def _recorded_digests(store: Path, values: dict[str, str]) -> dict[str, object]:
    """Everything a crop run, a chain gate or a seed chain recorded about this store."""

    root = _open(store)
    status = dict(root[RUN_PATH].attrs["detect_review_status"])
    crop = root[f"crop_runs/{CROP}"]
    gate = probes.detection_review_approved(values)
    return {
        "review gate": gate,
        "crop probe": probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate}),
        "review run probe": probes.refined_detect_review_run(values),
        "review status": canonical_json_sha256(status),
        "receipt": canonical_json_sha256(dict(status["selector_ineligible_candidate_receipt"])),
        "frame decisions": status["selector_ineligible_candidate_receipt"]["frame_decision_digest"],
        "composition record": dict(root.attrs["training_dataset_composition"]),
        "crop binding": dict(crop.attrs["training_crop_materialization_binding"]),
        # What a mask-seed chain holds a crop run to, row by row.
        "crop row signatures": np.asarray(crop["source_row_signature"][:]).tobytes(),
    }


# --------------------------------------------------------------------------
# acceptance writes the binding


def test_accepting_a_session_reviewed_run_binds_its_boxes_beside_the_status(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, spec_path = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    assert BOX_BINDING_ATTR not in _run(store).attrs
    # A dry run, and a status that is not an approval, bind nothing. The dry
    # run shows the field the approval would carry; the other status has none.
    for extra, claimed in ((["--dry-run"], True), (["--state", "needs_review"], False)):
        capsys.readouterr()
        assert accept_detect_review.main([
            str(store), "--refined-run", RUN, "--intended-use", "training",
            "--reviewer", "tester", "--json", *extra,
        ]) == 0
        assert BOX_BINDING_ATTR not in _run(store).attrs
        assert (BOX_BINDING_STATUS_KEY in json.loads(capsys.readouterr().out)["payload"]) is claimed
    assert BOX_BINDING_STATUS_KEY not in _run(store).attrs["detect_review_status"]

    chain_fixtures._review_and_accept(store, monkeypatch)
    capsys.readouterr()

    run = _run(store)
    status = dict(run.attrs["detect_review_status"])
    binding = dict(run.attrs[BOX_BINDING_ATTR])
    frames, boxes = _rows(run)
    receipt = status["selector_ineligible_candidate_receipt"]
    assert (binding["schema_id"], binding["bound_by"]) == (BOX_BINDING_SCHEMA_ID, BOUND_BY_ACCEPTANCE)
    assert binding["source_refined_detect_run"] == RUN and "evidence" not in binding
    # The rule a review basis uses for boxes_at_acceptance: frame indices as
    # <i8 and boxes as <f4, in row order, and the row count. Nothing else.
    assert binding["boxes"] == written_boxes_record(frames, boxes)
    assert set(binding["boxes"]) == {
        "digest_rule", "row_count", "frame_indices_dtype", "frame_indices_sha256",
        "bbox_norm_coords_dtype", "bbox_norm_coords_sha256",
    }
    assert binding["row_sha256_16"] == row_digests(frames, boxes) and len(binding["row_sha256_16"]) == 3
    # The review it belongs to.
    assert binding["review_status_sha256"] == canonical_json_sha256(status)
    assert binding["candidate_receipt_sha256"] == canonical_json_sha256(dict(receipt))
    assert binding["frame_decision_digest"] == receipt["frame_decision_digest"]
    # No digest of the boxes or of the binding is in the status: its digest is
    # what the crop gate records, and the binding holds that digest.
    assert not {"boxes", "box_binding", BOX_BINDING_ATTR} & set(status)
    # The status says its approval was made with a binding, and nothing more
    # than main's status holds.
    assert status[BOX_BINDING_STATUS_KEY] == BOX_BINDING_SCHEMA_VERSION == binding["schema_version"]
    assert set(status) == chain_fixtures.CANDIDATE_STATUS_KEYS_BEFORE_BOX_BINDINGS | {BOX_BINDING_STATUS_KEY}
    assert _admit(store)["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE
    _gate(store)


def test_accepting_a_review_basis_run_binds_the_boxes_its_evidence_records(
    tmp_path: Path, capsys
) -> None:
    store = recovered._recovered_store(tmp_path / "rec_a_recovered_training.zarr")
    recovered._publish(store)
    box_seed.seed_refined_detect_from_recovered_boxes(store, run_name=recovered.BOXES_RUN, apply=True)
    code, out = recovered._accept(
        store, recovered.BOXES_RUN, basis=REVIEW_BASIS_RECOVERED_HISTORICAL, method="manual",
        capsys=capsys,
    )
    assert code == 0, out
    anchor_seed.seed_refined_detect_from_keypoint_anchor(
        store, anchor="swim_bladder", run_name=recovered.ANCHOR_RUN,
        source_refined_run=recovered.BOXES_RUN, apply=True,
    )
    code, out = recovered._accept(
        store, recovered.ANCHOR_RUN, basis=REVIEW_BASIS_DERIVED_FROM_KEYPOINTS,
        method="algorithmic", capsys=capsys,
    )
    assert code == 0, out

    for name in (recovered.BOXES_RUN, recovered.ANCHOR_RUN):
        run = _run(store, name=name)
        status = run.attrs["detect_review_status"]
        binding = run.attrs[BOX_BINDING_ATTR]
        # One rule: the binding's digest is the basis evidence's digest.
        assert binding["boxes"] == status["review_basis_evidence"]["boxes_at_acceptance"]
        assert binding["bound_by"] == BOUND_BY_ACCEPTANCE
        assert binding["review_status_sha256"] == canonical_json_sha256(dict(status))
        assert status[BOX_BINDING_STATUS_KEY] == BOX_BINDING_SCHEMA_VERSION
        # The store's consolidated metadata, which recovered stores are read
        # through, holds the binding too.
        consolidated = zarr.open_group(str(store), mode="r", use_consolidated=True)
        assert consolidated[f"refined_detect_runs/{name}"].attrs[BOX_BINDING_ATTR] == binding
    recovered.validate_recovered_recording(store, require_source_only=True)


# --------------------------------------------------------------------------
# what takes the run for training compares it


def test_a_box_moved_after_acceptance_is_refused_by_the_admission_and_by_the_crop_gate(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, values = _accepted_store(tmp_path, monkeypatch, capsys)
    gate = probes.detection_review_approved(values)
    _add_crops(store, tmp_path)
    assert probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})

    _move_a_box(store)

    refused = "boxes are not the boxes bound to its approval: 1 of 3 rows differ, starting with rows \\[1\\]"
    with pytest.raises(NamedRefinedRunError, match=refused) as named:
        _admit(store)
    # The refusal names the run, once.
    assert str(named.value).startswith(RUN_PATH) and str(named.value).count(RUN_PATH) == 1
    with pytest.raises(composition.TrainingDatasetCompositionError, match=refused):
        _gate(store)
    with pytest.raises(probes.ProbeNotSatisfied, match=refused):
        probes.detection_review_approved(values)
    with pytest.raises(probes.ProbeNotSatisfied, match=refused):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    # The crop step's own re-read refuses too: no second crop run from moved boxes.
    with pytest.raises(Exception, match=refused):
        _add_crops(store, tmp_path, run_id="crop_nov_v2")
    assert not (store / "crop_runs" / "crop_nov_v2").exists()
    capsys.readouterr()


def _binding(store: Path) -> dict:
    return dict(_run(store).attrs[BOX_BINDING_ATTR])


def _set_binding(store: Path, binding: dict) -> None:
    _run(store, "r+").attrs[BOX_BINDING_ATTR] = binding


def test_a_binding_that_is_removed_copied_or_altered_is_not_taken(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, values = _accepted_store(tmp_path, monkeypatch, capsys)
    good = _binding(store)

    # Removed. The status says the approval was made with a binding, so the
    # run is not one accepted before bindings existed: everything refuses it.
    del _run(store, "r+").attrs[BOX_BINDING_ATTR]
    with pytest.raises(NamedRefinedRunError, match=BINDING_REMOVED) as named:
        _admit(store)
    assert str(named.value).count(RUN_PATH) == 1
    with pytest.raises(composition.TrainingDatasetCompositionError, match=BINDING_REMOVED):
        _gate(store)
    with pytest.raises(probes.ProbeNotSatisfied, match=BINDING_REMOVED):
        probes.detection_review_approved(values)

    not_a_record = "is not a palette.detect_review_box_binding record"
    cases = [
        # Copied from another run of the same shape.
        ("was made for 'another_run', not for this run",
         {**good, "source_refined_detect_run": "another_run"}),
        # Made for another review of this run: another store's copy of the
        # run, or an earlier approval.
        ("made for another review \\(review_status_sha256 differs\\)",
         {**good, "review_status_sha256": "0" * 64}),
        ("made for another review \\(candidate_receipt_sha256 differs\\)",
         {**good, "candidate_receipt_sha256": "0" * 64}),
        ("made for another review \\(frame_decision_digest differs\\)",
         {**good, "frame_decision_digest": "0" * 64}),
        # Its digest of the boxes edited.
        ("boxes are not the boxes bound to its approval",
         {**good, "boxes": {**good["boxes"], "bbox_norm_coords_sha256": "0" * 64}}),
        ("it now has 3 rows and 2 were bound", {**good, "boxes": {**good["boxes"], "row_count": 2}}),
        # Not this record at all.
        (not_a_record, {**good, "schema_version": 2}),
        (not_a_record, {**good, "bound_by": "someone"}),
        # A binding that claims crop-run evidence cites it; one made at acceptance cites none.
        (not_a_record, {**good, "bound_by": BOUND_BY_CROP_RUN_EVIDENCE}),
        (not_a_record, {**good, "evidence": {"crop_run": CROP}}),
        # Replaced by a binding of the other kind: the status says the binding
        # was written at acceptance.
        ("the binding written at acceptance was removed or replaced",
         {**good, "bound_by": BOUND_BY_CROP_RUN_EVIDENCE, "evidence": {"crop_run": CROP}}),
    ]
    for message, binding in cases:
        _set_binding(store, binding)
        with pytest.raises(NamedRefinedRunError, match=message):
            _admit(store)
        with pytest.raises(composition.TrainingDatasetCompositionError, match=message):
            _gate(store)
        with pytest.raises(probes.ProbeNotSatisfied, match=message):
            probes.detection_review_approved(values)

    _set_binding(store, good)
    assert _admit(store)["box_binding"]["sha256"] == canonical_json_sha256(good)
    _gate(store)


def test_a_binding_does_not_outlive_the_review_it_was_made_for(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Reopened, then approved again by a tool that binds nothing: refused."""

    store, values = _accepted_store(tmp_path, monkeypatch, capsys)
    first = _binding(store)
    approved = dict(_run(store).attrs["detect_review_status"])

    # Reopened, as a saved box edit will reopen it. The binding stays in the store.
    _run(store, "r+").attrs["detect_review_status"] = {
        **approved, "state": "needs_review", "method": "reopened_by_box_edit",
    }
    assert _binding(store) == first
    with pytest.raises(NamedRefinedRunError, match="is not approved for training"):
        _admit(store)

    # Approved again by writing the status, without accept_detect_review: the
    # status is an approval, with the same receipt, and no new binding.
    _move_a_box(store)
    _run(store, "r+").attrs["detect_review_status"] = {
        **approved, "timestamp_utc": "2027-01-05T10:00:00+00:00", "notes": "approved again",
    }
    assert _binding(store) == first
    stale = "box binding was made for another review"
    with pytest.raises(NamedRefinedRunError, match=stale):
        _admit(store)
    with pytest.raises(composition.TrainingDatasetCompositionError, match=stale):
        _gate(store)
    with pytest.raises(probes.ProbeNotSatisfied, match=stale):
        probes.detection_review_approved(values)

    # Accepted again with the command: bound to the new review and the moved box.
    chain_fixtures._review_and_accept(store, monkeypatch)
    capsys.readouterr()
    second = _binding(store)
    assert second["review_status_sha256"] != first["review_status_sha256"]
    assert second["boxes"] != first["boxes"]
    assert _admit(store)["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE
    _gate(store)


def test_the_binding_names_how_many_rows_differ() -> None:
    frames = np.arange(5)
    boxes = np.tile(np.asarray([[0.5, 0.5, 0.1, 0.1]]), (5, 1))
    status = {"state": "approved"}
    binding = build_box_binding(
        run_name="r", status=status, frame_indices=frames, bbox_norm_coords=boxes,
        bound_by=BOUND_BY_ACCEPTANCE,
    )
    assert check_box_binding(
        binding, run_name="r", status=status, frame_indices=frames, bbox_norm_coords=boxes
    ) == BOUND_BY_ACCEPTANCE
    # The stored dtype is not part of the rule.
    assert check_box_binding(
        binding, run_name="r", status=status, frame_indices=frames.astype(np.int32),
        bbox_norm_coords=boxes.astype(np.float32),
    ) == BOUND_BY_ACCEPTANCE

    moved = boxes.copy()
    moved[[1, 4], 1] += 0.02
    with pytest.raises(BoxBindingError, match="2 of 5 rows differ, starting with rows \\[1, 4\\]"):
        check_box_binding(binding, run_name="r", status=status, frame_indices=frames, bbox_norm_coords=moved)
    reordered = frames.copy()
    reordered[[0, 1]] = reordered[[1, 0]]
    with pytest.raises(BoxBindingError, match="2 of 5 rows differ"):
        check_box_binding(binding, run_name="r", status=status, frame_indices=reordered, bbox_norm_coords=boxes)
    with pytest.raises(BoxBindingError, match="it now has 4 rows and 5 were bound"):
        check_box_binding(binding, run_name="r", status=status, frame_indices=frames[:4], bbox_norm_coords=boxes[:4])
    with pytest.raises(BoxBindingError, match="it now has 6 rows and 5 were bound"):
        check_box_binding(
            binding, run_name="r", status=status, frame_indices=np.arange(6),
            bbox_norm_coords=np.vstack([boxes, boxes[:1]]),
        )


# --------------------------------------------------------------------------
# a run accepted before bindings: the crop run is the proof


def test_adding_a_binding_changes_nothing_an_existing_store_recorded(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # Accepted as origin/main accepts: the status holds main's keys and no more.
    store, values = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    before, files_before = _recorded_digests(store, values), _files(store)
    status_before = dict(_run(store).attrs["detect_review_status"])
    status_text_before = _stored_status_text(store)
    selectors_before = {
        family: dict(_open(store)[family].attrs)
        for family in ("detect_runs", "refined_detect_runs", "crop_runs")
    }
    with pytest.raises(NamedRefinedRunError, match="carries no box binding"):
        _admit(store)

    # The dry run reports the proof and writes nothing.
    dry = bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN)
    assert (dry["status"], dry["crop_run"], dry["rows_compared"], dry["rows_differing"]) == (
        "would_bind", CROP, 3, 0,
    )
    # The three times and the edit marks: approved, never saved since it was
    # seeded, no row marked, crops cut afterwards.
    crop_completed = _open(store)[f"crop_runs/{CROP}"].attrs["palette_run_completed_at_utc"]
    assert dry["approved_at_utc"] == status_before["timestamp_utc"]
    assert dry["run_last_saved_at_utc"] is None
    assert dry["manual_edit_flags"] == {"rows": 3, "rows_marked_edited": 0}
    assert dry["crops_completed_at_utc"] == crop_completed > dry["approved_at_utc"]
    assert dry["save_check"] == bind_tool.NO_SAVE_RECORDED
    assert "not at approval time" in dry["what_this_shows"]
    assert _files(store) == files_before

    report = bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=True)

    assert report["status"] == "bound"
    files_after = _files(store)
    changed = sorted(name for name in files_after if files_after[name] != files_before.get(name))
    assert changed == [f"{RUN_PATH}/zarr.json"] and set(files_after) == set(files_before)
    # Every digest a crop run, a gate or a seed chain recorded is what it was,
    # and the crop probe still passes.
    assert _recorded_digests(store, values) == before
    assert dict(_run(store).attrs["detect_review_status"]) == status_before
    # The status as stored, key order included, and it still says nothing of
    # a binding: the binding is beside it.
    assert _stored_status_text(store) == status_text_before
    assert BOX_BINDING_STATUS_KEY not in status_before
    assert {
        family: dict(_open(store)[family].attrs)
        for family in ("detect_runs", "refined_detect_runs", "crop_runs")
    } == selectors_before

    binding = _binding(store)
    frames, boxes = _rows(_run(store))
    crop = _open(store)[f"crop_runs/{CROP}"]
    assert binding["bound_by"] == BOUND_BY_CROP_RUN_EVIDENCE
    assert binding["boxes"] == written_boxes_record(frames, boxes)
    assert binding["review_status_sha256"] == canonical_json_sha256(status_before)
    evidence = binding["evidence"]
    assert evidence["crop_run"] == CROP and evidence["row_count"] == 3
    assert evidence["crop_binding_digest"] == crop.attrs["training_crop_materialization_binding"]["payload_digest"]
    assert evidence["composition_digest"] == _open(store).attrs["training_dataset_composition"]["payload_digest"]
    assert evidence["crops_completed_at_utc"] == crop.attrs["palette_run_completed_at_utc"]
    assert evidence["source_frame_decision_digest"] == binding["frame_decision_digest"]

    record = _admit(store)
    assert record["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_CROP_RUN_EVIDENCE
    assert record["box_binding"] == {
        "bound_by": BOUND_BY_CROP_RUN_EVIDENCE, "bound_at_utc": binding["bound_at_utc"],
        "sha256": canonical_json_sha256(binding), "crop_run": CROP,
    }
    # A second run is a no-op, and a box moved now is refused like any other.
    again = bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=True)
    assert again["status"] == "already_bound" and _files(store) == files_after
    _move_a_box(store)
    with pytest.raises(NamedRefinedRunError, match="1 of 3 rows differ"):
        _admit(store)
    with pytest.raises(composition.TrainingDatasetCompositionError, match="1 of 3 rows differ"):
        _gate(store)
    with pytest.raises(bind_tool.BindRefused, match="already carries a box binding that does not hold"):
        bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=True)


def test_a_binding_made_at_acceptance_is_in_no_recorded_digest(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, values = _accepted_store(tmp_path, monkeypatch, capsys)
    _add_crops(store, tmp_path)
    with_binding = _recorded_digests(store, values)

    # The same binding with other bytes: nothing recorded changes.
    _set_binding(store, {**_binding(store), "bound_at_utc": "2026-12-24T00:00:00+00:00"})

    assert _recorded_digests(store, values) == with_binding


def _refused(store: Path, match: str, **options) -> str:
    before = _files(store)
    with pytest.raises(bind_tool.BindRefused, match=match) as refused:
        bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=True, **options)
    assert _files(store) == before
    return str(refused.value)


def test_one_differing_row_is_no_proof(tmp_path: Path, monkeypatch, capsys) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    _move_a_box(store, row=2)

    message = _refused(
        store,
        "1 of 3 rows differ between the run's boxes and the crop run's copy, starting with rows \\[2\\]",
    )

    assert f"no crop run proves the boxes of {RUN_PATH}" in message and f"crop_runs/{CROP}" in message
    assert ACCEPT_AGAIN in message


def test_a_change_only_visible_in_the_stored_dtype_is_no_proof(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    boxes = _run(store, "r+")["instances/bbox_norm_coords"]
    if np.dtype(boxes.dtype) != np.dtype(np.float64):
        pytest.skip("the fixture stores float32 boxes; nothing lies below float32")
    row = np.asarray(boxes[0])
    nudged = np.nextafter(row[0], 1.0)
    assert np.float32(nudged) == np.float32(row[0]) and nudged != row[0]
    row[0] = nudged
    boxes[0] = row

    # Bit for bit as float32 the rows are equal; the composition record's
    # digest of the stored array is not.
    message = _refused(store, "does not bind to the store's review")

    assert ACCEPT_AGAIN in message


def _crop_attr(name: str, value):
    def _change(store: Path) -> None:
        _open(store, "r+")[f"crop_runs/{CROP}"].attrs[name] = value

    return _change


def _drop_all_crops(store: Path) -> None:
    del _open(store, "r+")["crop_runs"]


def _crop_marked_running(store: Path) -> None:
    _open(store, "r+")[f"crop_runs/{CROP}"].attrs["palette_run_completion_status"] = "running"


def _status(**changes):
    def _change(store: Path) -> None:
        run = _run(store, "r+")
        run.attrs["detect_review_status"] = {**dict(run.attrs["detect_review_status"]), **changes}

    return _change


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_crop_attr("source_refined_detect_run", "refined_of_another_review"),
         "it was cut from refined run 'refined_of_another_review', not from this run"),
        (_crop_attr("source_frame_decision_digest", "1" * 64), "it was cut under other frame decisions"),
        (_crop_marked_running, "it is not marked complete"),
        (_drop_all_crops, "the store holds no crop run"),
        # The review on the run is not the one the crops were cut from.
        (_status(notes="approved again later"), "does not bind to the store's review"),
        (_status(state="needs_review"), "not a training candidate approved for training"),
        (_status(authority_scope=""), "not a training candidate approved for training"),
        (_status(intended_use="full_recording"), "not a training candidate approved for training"),
    ],
)
def test_the_backfill_refuses_without_a_crop_run_cut_from_this_review(
    tmp_path: Path, monkeypatch, capsys, change, match: str
) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    change(store)

    message = _refused(store, match)

    assert BOX_BINDING_ATTR not in _run(store).attrs
    if "not a training candidate" not in match:
        assert ACCEPT_AGAIN in message


def test_the_backfill_refuses_a_store_without_crops_and_a_named_crop_run_that_is_absent(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys, crops=False)

    assert ACCEPT_AGAIN in _refused(store, "the store holds no crop run")
    assert ACCEPT_AGAIN in _refused(store, "crop_runs/crop_absent is not in the store", crop_run="crop_absent")
    with pytest.raises(bind_tool.BindRefused, match="refined_detect_runs/absent is not in the store"):
        bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run="absent")


def test_the_command_is_a_dry_run_unless_told_to_apply(tmp_path: Path, monkeypatch, capsys) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    before = _files(store)

    approved = _run(store).attrs["detect_review_status"]["timestamp_utc"]
    crops_completed = _open(store)[f"crop_runs/{CROP}"].attrs["palette_run_completed_at_utc"]
    saves = {
        "approved_at_utc": approved, "run_last_saved_at_utc": None,
        "manual_edit_flags": {"rows": 3, "rows_marked_edited": 0},
    }

    assert bind_tool.main([str(store), "--refined-run", RUN, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["status"], report["crop_run"]) == ("would_bind", CROP)
    assert report["binding"]["bound_by"] == BOUND_BY_CROP_RUN_EVIDENCE
    assert report["run_boxes_are_float32_values"] in (True, False)
    assert {key: report[key] for key in saves} == saves
    assert report["crops_completed_at_utc"] == crops_completed
    assert report["what_this_shows"] == bind_tool.WHAT_THIS_SHOWS
    assert _files(store) == before

    # The dry run and the apply print the same three times and the limit.
    for extra, status in (([], "would_bind"), (["--crop-run", CROP, "--apply"], "bound")):
        assert bind_tool.main([str(store), "--refined-run", RUN, *extra]) == 0
        printed = capsys.readouterr().out
        assert f"status: {status}" in printed and "rows compared: 3; rows differing: 0" in printed
        assert f"approved at: {approved}" in printed
        assert "run last saved at: no save recorded" in printed
        assert "rows marked as edited by hand: 0 of 3" in printed
        assert f"crops completed at: {crops_completed}" in printed
        assert f"what this shows: {bind_tool.WHAT_THIS_SHOWS}" in printed
    assert _binding(store)["evidence"]["crop_run"] == CROP
    # A run that is already bound reports them too.
    assert bind_tool.main([str(store), "--refined-run", RUN, "--json"]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["status"] == "already_bound" and {key: again[key] for key in saves} == saves

    _move_a_box(store)
    assert bind_tool.main([str(store), "--refined-run", RUN, "--apply", "--json"]) == 1
    assert "does not hold" in json.loads(capsys.readouterr().out)["error"]


# --------------------------------------------------------------------------
# the backfill: a run saved after its approval is not bound


def _marks(store: Path) -> list[bool]:
    return np.asarray(_run(store)["instances/manual_edit_flags"][:]).tolist()


def _last_save(store: Path) -> str | None:
    return _run(store).attrs.get(bind_tool.RUN_LAST_SAVE_ATTR)


@pytest.mark.parametrize(("move", "marked"), [(0.01, 1), (0.0, 0)])
def test_a_run_saved_in_the_review_app_after_its_approval_is_not_bound_from_later_crops(
    tmp_path: Path, monkeypatch, capsys, move: float, marked: int
) -> None:
    """Accepted before bindings; a box saved in the box app; crops cut; the backfill.

    The crop gate takes a run without a binding, so the crops are cut from
    the saved boxes and hold them. The store records the save, and the
    backfill refuses on it. A save that moved nothing is refused too: the
    time says a save happened, not what it changed.

    The save is made as the app made it before a box edit reopened the
    review: stores saved that way exist, still approved, and are what the
    backfill must refuse. With the rule, the same save reopens the review
    (test_box_edit_reopens_review.py).
    """

    store, values = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys, crops=False)
    status_text = _stored_status_text(store)
    approved = _run(store).attrs["detect_review_status"]["timestamp_utc"]
    boxes_approved = _rows(_run(store))[1].copy()
    assert _last_save(store) is None and _marks(store) == [False, False, False]

    _save_in_the_review_app(store, monkeypatch, row=1, move=move, reopens_review=False)

    # The save recorded its time on the run and marked the row it changed.
    # The status is as it was: still approved.
    saved = _last_save(store)
    assert saved is not None and saved > approved
    assert _marks(store) == [False, bool(marked), False]
    assert _stored_status_text(store) == status_text
    assert (not np.array_equal(_rows(_run(store))[1], boxes_approved)) is bool(marked)
    # The crop gate passes the run, and the crops are cut from the saved boxes.
    gate = probes.detection_review_approved(values)
    _add_crops(store, tmp_path)
    assert probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    crop_boxes = np.asarray(_open(store)[f"crop_runs/{CROP}/bbox_norm_coords"][:])
    assert np.array_equal(crop_boxes, _rows(_run(store))[1].astype(np.float32))

    before = _files(store)
    refused = (
        f"{RUN_PATH} was saved after it was approved: its last recorded save "
        f"\\(curation_updated_at_utc\\) is {saved.replace('+', '[+]')} and its approval "
        f"\\(detect_review_status.timestamp_utc\\) is {approved.replace('+', '[+]')}; "
        f"{marked} of 3 rows are marked as edited by hand"
    )
    for apply in (False, True):
        with pytest.raises(bind_tool.BindRefused, match=refused) as raised:
            bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=apply)
        assert "is no proof of the boxes that were approved" in str(raised.value)
        assert "Review the run and accept it again with accept_detect_review" in str(raised.value)
        assert raised.value.facts == {
            "approved_at_utc": approved, "run_last_saved_at_utc": saved,
            "manual_edit_flags": {"rows": 3, "rows_marked_edited": marked},
        }
    # The command: refused in both modes, with the times in its output.
    assert bind_tool.main([str(store), "--refined-run", RUN, "--apply", "--json"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert "was saved after it was approved" in printed["error"]
    assert (printed["approved_at_utc"], printed["run_last_saved_at_utc"]) == (approved, saved)
    assert printed["manual_edit_flags"] == {"rows": 3, "rows_marked_edited": marked}
    assert bind_tool.main([str(store), "--refined-run", RUN]) == 1
    errors = capsys.readouterr().err
    assert "Refused: " in errors and f"approved at: {approved}" in errors
    assert f"run last saved at: {saved}" in errors
    assert f"rows marked as edited by hand: {marked} of 3" in errors
    assert _files(store) == before and BOX_BINDING_ATTR not in _run(store).attrs

    # So the run stays unbound, and the set route does not take it.
    with pytest.raises(NamedRefinedRunError, match="carries no box binding"):
        _admit(store)
    with pytest.raises(ValueError, match="carries no box binding"):
        named_fixtures._prepare(tmp_path, [store], "--refined-run", RUN)
    assert not (tmp_path / "set").exists()


def test_a_run_edited_in_the_review_app_before_its_approval_is_bound(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = _store_accepted_before_bindings(
        tmp_path, monkeypatch, capsys,
        before_review=lambda path: _save_in_the_review_app(path, monkeypatch),
    )
    approved = _run(store).attrs["detect_review_status"]["timestamp_utc"]
    saved = _last_save(store)
    assert saved is not None and saved < approved and _marks(store) == [False, True, False]

    report = bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=True)

    assert report["status"] == "bound"
    assert report["save_check"] == bind_tool.NO_SAVE_AFTER_APPROVAL
    assert (report["approved_at_utc"], report["run_last_saved_at_utc"]) == (approved, saved)
    assert report["manual_edit_flags"] == {"rows": 3, "rows_marked_edited": 1}
    assert _admit(store)["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_CROP_RUN_EVIDENCE


def _drop_last_save(store: Path) -> None:
    # What an attribute written through an older store handle does to the run.
    del _run(store, "r+").attrs[bind_tool.RUN_LAST_SAVE_ATTR]


def test_rows_marked_as_edited_without_a_save_time_are_refused(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # Edited before the approval, which would pass; then the save time is
    # lost. The marks carry no time, so nothing dates the edit.
    store, _ = _store_accepted_before_bindings(
        tmp_path, monkeypatch, capsys,
        before_review=lambda path: _save_in_the_review_app(path, monkeypatch),
        before_crops=_drop_last_save,
    )
    assert _last_save(store) is None and _marks(store) == [False, True, False]

    message = _refused(
        store,
        "1 of 3 rows are marked as edited by hand \\(instances/manual_edit_flags\\) and the run "
        "records no time of its last save \\(curation_updated_at_utc\\)",
    )

    assert "nothing shows that it was not edited after its approval" in message


def _status_time(value):
    def _change(store: Path) -> None:
        run = _run(store, "r+")
        status = dict(run.attrs["detect_review_status"])
        if value is None:
            del status["timestamp_utc"]
        else:
            status["timestamp_utc"] = value
        run.attrs["detect_review_status"] = status

    return _change


def _save_time(value: str):
    def _change(store: Path) -> None:
        _run(store, "r+").attrs[bind_tool.RUN_LAST_SAVE_ATTR] = value

    return _change


def _drop_the_edit_marks(store: Path) -> None:
    del _run(store, "r+")["instances"]["manual_edit_flags"]


def _marks_of_another_length(store: Path) -> None:
    instances = _run(store, "r+")["instances"]
    del instances["manual_edit_flags"]
    instances.create_array("manual_edit_flags", data=np.zeros(2, dtype=bool))


def _marks_that_are_not_booleans(store: Path) -> None:
    # One value per row, all zero, but numbers: not the array the saves write.
    instances = _run(store, "r+")["instances"]
    del instances["manual_edit_flags"]
    instances.create_array("manual_edit_flags", data=np.zeros(3, dtype=np.uint8))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_status_time(None), "the time of its approval \\(detect_review_status.timestamp_utc\\) is None"),
        (_status_time("2026-12-20 10:00:00"), "the time of its approval .* is '2026-12-20 10:00:00', not a time with a UTC offset"),
        (_status_time("last week"), "the time of its approval .* is 'last week'"),
        (_save_time("yesterday"), "the time of its last save \\(curation_updated_at_utc\\) is 'yesterday'"),
        (_save_time("2026-12-20T10:00:00"), "the time of its last save .* not a time with a UTC offset"),
        (_drop_the_edit_marks, "the run holds no instances/manual_edit_flags of one boolean per row and the run records no time"),
        (_marks_of_another_length, "the run holds no instances/manual_edit_flags of one boolean per row"),
        (_marks_that_are_not_booleans, "the run holds no instances/manual_edit_flags of one boolean per row"),
    ],
)
def test_a_time_or_edit_mark_that_cannot_be_read_is_a_refusal_not_a_pass(
    tmp_path: Path, monkeypatch, capsys, change, match: str
) -> None:
    # Changed before the crops are cut, so the crop run binds to the store as
    # changed and only the save check stands between the run and a binding.
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys, before_crops=change)

    message = _refused(store, match)

    assert "Review the run and accept it again with accept_detect_review" in message


def test_a_save_time_equal_to_or_before_the_approval_passes(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    approved = _run(store).attrs["detect_review_status"]["timestamp_utc"]

    # A time written with another offset is compared as a time, not as text.
    for saved in (approved, "2026-01-01T00:00:00+00:00", approved.replace("+00:00", "Z")):
        _save_time(saved)(store)
        report = bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN)
        assert (report["status"], report["save_check"]) == ("would_bind", bind_tool.NO_SAVE_AFTER_APPROVAL)
    _save_time("2099-01-01T00:00:00-08:00")(store)
    _refused(store, "was saved after it was approved")


def test_a_box_written_into_the_array_before_the_crops_is_bound_which_is_the_stated_limit(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """What the save check cannot see, as the command's own report says.

    A box changed by writing the array leaves no save time and no edit mark.
    Crops cut afterwards hold the changed box, so every comparison passes.
    """

    store, _ = _store_accepted_before_bindings(
        tmp_path, monkeypatch, capsys, before_crops=_move_a_box
    )
    assert _last_save(store) is None and _marks(store) == [False, False, False]

    report = bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=True)

    assert (report["status"], report["save_check"]) == ("bound", bind_tool.NO_SAVE_RECORDED)
    assert "a box changed by writing the array directly leaves no save time and no edit mark" in (
        report["what_this_shows"]
    )
    assert "not at approval time" in report["what_this_shows"]


# --------------------------------------------------------------------------
# a run accepted with a binding is never "accepted before bindings existed"


def test_the_backfill_does_not_bind_a_run_whose_status_says_it_was_accepted_with_a_binding(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, values = _accepted_store(tmp_path, monkeypatch, capsys)
    gate = probes.detection_review_approved(values)
    _add_crops(store, tmp_path)
    assert _run(store).attrs["detect_review_status"][BOX_BINDING_STATUS_KEY] == BOX_BINDING_SCHEMA_VERSION

    # The binding is removed by hand. The boxes are the approved ones and the
    # crop run would prove them; the run is still not one to bind.
    del _run(store, "r+").attrs[BOX_BINDING_ATTR]

    before = _files(store)
    for apply in (False, True):
        with pytest.raises(bind_tool.BindRefused, match=BINDING_REMOVED) as refused:
            bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN, apply=apply)
        assert "This command binds only runs accepted before bindings existed." in str(refused.value)
        assert "accept it again with accept_detect_review" in str(refused.value)
    assert _files(store) == before
    # Nothing takes the run: not the gates, not the crop probe, not a second crop run.
    with pytest.raises(probes.ProbeNotSatisfied, match=BINDING_REMOVED):
        probes.detection_review_approved(values)
    with pytest.raises(probes.ProbeNotSatisfied, match=BINDING_REMOVED):
        probes.training_store_crop_run({**values, probes.GATE_EVIDENCE_KEY: gate})
    with pytest.raises(Exception, match=BINDING_REMOVED):
        _add_crops(store, tmp_path, run_id="crop_nov_v2")
    with pytest.raises(ValueError, match=BINDING_REMOVED):
        named_fixtures._prepare(tmp_path, [store], "--refined-run", RUN)
    assert not (store / "crop_runs" / "crop_nov_v2").exists() and not (tmp_path / "set").exists()

    # Accepted again: a new status, a new binding, admitted.
    chain_fixtures._review_and_accept(store, monkeypatch)
    capsys.readouterr()
    assert _admit(store)["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE


def test_a_status_that_names_another_binding_version_is_refused(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = _accepted_store(tmp_path, monkeypatch, capsys)
    run = _run(store, "r+")
    status = dict(run.attrs["detect_review_status"])
    good = dict(run.attrs[BOX_BINDING_ATTR])

    for value in (2, "1", True, None):
        claimed = {**status, BOX_BINDING_STATUS_KEY: value}
        run.attrs["detect_review_status"] = claimed
        # Bound to this status, so only the version it names is wrong.
        run.attrs[BOX_BINDING_ATTR] = {**good, "review_status_sha256": canonical_json_sha256(claimed)}
        with pytest.raises(NamedRefinedRunError, match="the binding written at acceptance was removed or replaced"):
            _admit(store)
        with pytest.raises(composition.TrainingDatasetCompositionError, match="removed or replaced"):
            _gate(store)
        # Without a binding, any value of the field is a claim.
        del run.attrs[BOX_BINDING_ATTR]
        with pytest.raises(composition.TrainingDatasetCompositionError, match=BINDING_REMOVED):
            _gate(store)


def test_the_binding_writer_refuses_a_status_that_disagrees_with_it_about_a_binding(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The status says a binding is written exactly when one is, or nothing is bound."""

    store, _ = _accepted_store(tmp_path, monkeypatch, capsys)
    run = _run(store, "r+")
    status = dict(run.attrs["detect_review_status"])
    bound = dict(run.attrs[BOX_BINDING_ATTR])
    without_field = {key: value for key, value in status.items() if key != BOX_BINDING_STATUS_KEY}
    cases = [
        # An approval that would be bound, whose status does not say so.
        (without_field, "does not record a box binding .box_binding_schema_version. and this "
                        "acceptance writes one of schema version 1"),
        # A status that is not an approval and says a binding was written.
        ({**status, "state": "needs_review"},
         "records a box binding .box_binding_schema_version. and this acceptance does not write one"),
        # An approval that names another version than the one written.
        ({**status, BOX_BINDING_STATUS_KEY: 2}, "records a box binding .* writes one of schema version 1"),
    ]
    for written, message in cases:
        run.attrs["detect_review_status"] = written
        with pytest.raises(BoxBindingError, match=message):
            write_box_binding_at_acceptance(run, RUN)
        # Nothing was written: the binding on the run is the earlier one.
        assert dict(_run(store).attrs[BOX_BINDING_ATTR]) == bound
    run.attrs["detect_review_status"] = status
    assert write_box_binding_at_acceptance(run, RUN)["boxes"] == bound["boxes"]


def test_an_acceptance_whose_status_and_binding_disagree_fails_and_binds_nothing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # The command decides once whether it binds (acceptance_binds_boxes) and
    # the writer checks the status it is given against that. Here the two
    # are made to disagree: the status is written without the field.
    store, spec_path = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    backend.resolve_review_context(str(store), refined_run=RUN, include_all=True)
    monkeypatch.setattr(accept_detect_review, "acceptance_binds_boxes", lambda *_a, **_k: False)
    capsys.readouterr()

    code = accept_detect_review.main([
        str(store), "--refined-run", RUN, "--strict", "--state", "approved",
        "--intended-use", "training", "--reviewer", "tester",
        "--selector-ineligible-candidate", "--json",
    ])

    assert code == 1
    assert "does not record a box binding" in json.loads(capsys.readouterr().out)["error"]
    assert BOX_BINDING_ATTR not in _run(store).attrs


# --------------------------------------------------------------------------
# the admission's advice for a run without a binding


def test_the_refusal_of_an_unbound_run_says_what_to_do_from_what_the_store_holds(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys, crops=False)

    with pytest.raises(NamedRefinedRunError, match="carries no box binding") as no_crops:
        _admit(store)
    message = str(no_crops.value)
    assert (
        "The store holds no crop run cut from this run: accept it again with "
        "accept_detect_review, which records the boxes."
    ) in message
    assert "bind_detect_review_boxes_from_crop_run" not in message

    _add_crops(store, tmp_path)
    with pytest.raises(NamedRefinedRunError, match="carries no box binding") as with_crops:
        _admit(store)
    message = str(with_crops.value)
    assert (
        f"The store holds crop runs cut from this run ({CROP}), and its record of its crops "
        "(training_dataset_composition) is of the review status on the run now: add the "
        "binding with fisheye.utils.bind_detect_review_boxes_from_crop_run, which writes it "
        "only if a crop run proves the boxes and changes neither the approval nor the crops. "
        "If it refuses, its message says why and what to do. Do not accept the run again "
        "only to get a binding: a new approval is a new review status, and crop runs cut "
        "from the present one, with everything made from them, no longer bind to it."
    ) in message
    # And the backfill does bind here.
    assert bind_tool.bind_detect_review_boxes_from_crop_run(store, refined_run=RUN)["status"] == "would_bind"

    # A crop run cut from another box run is not one of this run's.
    _crop_attr("source_refined_detect_run", "refined_of_another_review")(store)
    with pytest.raises(NamedRefinedRunError, match="The store holds no crop run cut from this run"):
        _admit(store)


NOT_OF_THIS_REVIEW = (
    f"The store holds crop runs cut from this run ({CROP}), but its record of its crops "
    "(training_dataset_composition) is absent or is not of this run under the review status "
    "on it now: crops were published for another box run since, or this run was accepted "
    "again or its status changed after its crops were cut. Those crop runs do not bind to the present "
    "approval, so fisheye.utils.bind_detect_review_boxes_from_crop_run refuses to bind the "
    "boxes from them. Accept the run again with accept_detect_review, which records the "
    "boxes; its crops are then cut again."
)


def test_the_advice_does_not_send_a_run_to_the_backfill_when_its_crops_are_of_another_status(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Accepted with a binding, crops cut, then the binding and the status field removed by hand.

    The run then reads as one accepted before bindings existed, and nothing
    here detects the hand edit. What the store does show is that its crops
    were cut from another review status than the one on the run now, so the
    backfill cannot bind from them, and the advice says that instead of
    naming the backfill.
    """

    store, _ = _accepted_store(tmp_path, monkeypatch, capsys)
    _add_crops(store, tmp_path)
    run = _run(store, "r+")
    status = dict(run.attrs["detect_review_status"])
    del status[BOX_BINDING_STATUS_KEY]
    run.attrs["detect_review_status"] = status
    del run.attrs[BOX_BINDING_ATTR]

    with pytest.raises(NamedRefinedRunError, match="carries no box binding") as refused:
        _admit(store)
    message = str(refused.value)
    assert NOT_OF_THIS_REVIEW in message
    assert "add the binding with" not in message
    # The backfill does refuse, for the reason the advice gives.
    assert ACCEPT_AGAIN in _refused(store, "it does not bind to the store's review")

    # Accepted again, as the advice says: bound and admitted.
    chain_fixtures._review_and_accept(store, monkeypatch)
    capsys.readouterr()
    assert _admit(store)["boxes_bound_to_approval"] == BOXES_COMPARED_WITH_ACCEPTANCE


def test_the_advice_is_the_same_for_a_run_accepted_again_after_its_crops_were_cut(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # Nothing edited by hand: accepted before bindings existed, crops cut,
    # then accepted again before bindings existed. The crops are of the
    # first approval.
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    with chain_fixtures.accepting_as_before_box_bindings():
        chain_fixtures._review_and_accept(store, monkeypatch)
    capsys.readouterr()

    with pytest.raises(NamedRefinedRunError, match="carries no box binding") as refused:
        _admit(store)

    assert NOT_OF_THIS_REVIEW in str(refused.value)
    _refused(store, "it does not bind to the store's review")


# --------------------------------------------------------------------------
# one crop row per box


def _one_more_crop_row(store: Path) -> None:
    crop = _open(store, "r+")[f"crop_runs/{CROP}"]
    rows = int(crop["instance_key"].shape[0])
    for name in ("instance_key", "bbox_norm_coords", "source_frame_indices"):
        array = crop[name]
        last = np.asarray(array[rows - 1])
        array.resize((rows + 1, *array.shape[1:]))
        array[rows] = last + 1 if name == "instance_key" else last


def _a_crop_row_of_another_box(store: Path) -> None:
    keys = _open(store, "r+")[f"crop_runs/{CROP}/instance_key"]
    keys[2] = np.uint64(int(keys[2]) + 1)


@pytest.mark.parametrize(
    ("change", "counted"),
    [
        (_one_more_crop_row, "3 boxes, 4 crop rows, 0 boxes without a crop row"),
        (_a_crop_row_of_another_box, "3 boxes, 3 crop rows, 1 boxes without a crop row"),
    ],
)
def test_a_crop_run_without_exactly_one_row_per_box_is_no_proof(
    tmp_path: Path, monkeypatch, capsys, change, counted: str
) -> None:
    store, _ = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    change(store)

    message = _refused(store, f"it does not hold exactly one crop row per box \\({counted}\\)")

    assert f"crop_runs/{CROP}" in message and ACCEPT_AGAIN in message
