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
    BoxBindingError,
    build_box_binding,
    check_box_binding,
    row_digests,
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
from fisheye.utils import accept_detect_review
from fisheye.utils import bind_detect_review_boxes_from_crop_run as bind_tool
from fisheye.utils import seed_refined_detect_from_keypoint_anchor as anchor_seed
from fisheye.utils import seed_refined_detect_from_recovered_boxes as box_seed

from tests.unit.fisheye import test_recovered_training_frame_base as recovered
from tests.unit.fisheye import test_training_store_chain as chain_fixtures

RUN = chain_fixtures.REFINED_RUN
DETECT = chain_fixtures.DETECT_RUN
CROP = chain_fixtures.CROP_RUN
RUN_PATH = f"refined_detect_runs/{RUN}"
ACCEPT_AGAIN = "must be accepted again with accept_detect_review"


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


def _accepted_store(tmp_path: Path, monkeypatch, capsys) -> tuple[Path, dict[str, str]]:
    """A chain-built store whose box review was accepted after a review session."""

    store, spec_path = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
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
    tmp_path: Path, monkeypatch, capsys, *, crops: bool = True
) -> tuple[Path, dict[str, str]]:
    """An accepted store as every store accepted before this change is: no box binding."""

    store, values = _accepted_store(tmp_path, monkeypatch, capsys)
    del _run(store, "r+").attrs[BOX_BINDING_ATTR]
    if crops:
        _add_crops(store, tmp_path)
    return store, values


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
    # A dry run, and a status that is not an approval, bind nothing.
    for extra in (["--dry-run"], ["--state", "needs_review"]):
        assert accept_detect_review.main([
            str(store), "--refined-run", RUN, "--intended-use", "training",
            "--reviewer", "tester", "--json", *extra,
        ]) == 0
        assert BOX_BINDING_ATTR not in _run(store).attrs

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
    # Nothing was added to the status: its digest is what the crop gate records.
    assert not {"boxes", "box_binding", BOX_BINDING_ATTR} & set(status)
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

    # Removed. The admission refuses: a session approval without a binding
    # does not say which boxes it is of.
    del _run(store, "r+").attrs[BOX_BINDING_ATTR]
    with pytest.raises(NamedRefinedRunError, match="carries no box binding"):
        _admit(store)
    # The crop gate cannot tell this run from one accepted before bindings
    # existed, which it must keep taking, so it passes it as it always did.
    _gate(store)
    assert probes.detection_review_approved(values)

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
    store, values = _store_accepted_before_bindings(tmp_path, monkeypatch, capsys)
    before, files_before = _recorded_digests(store, values), _files(store)
    status_before = dict(_run(store).attrs["detect_review_status"])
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

    del _run(store, "r+").attrs[BOX_BINDING_ATTR]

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

    assert bind_tool.main([str(store), "--refined-run", RUN, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["status"], report["crop_run"]) == ("would_bind", CROP)
    assert report["binding"]["bound_by"] == BOUND_BY_CROP_RUN_EVIDENCE
    assert report["run_boxes_are_float32_values"] in (True, False)
    assert _files(store) == before

    assert bind_tool.main([str(store), "--refined-run", RUN, "--crop-run", CROP, "--apply"]) == 0
    printed = capsys.readouterr().out
    assert "status: bound" in printed and "rows compared: 3; rows differing: 0" in printed
    assert _binding(store)["evidence"]["crop_run"] == CROP

    _move_a_box(store)
    assert bind_tool.main([str(store), "--refined-run", RUN, "--apply", "--json"]) == 1
    assert "does not hold" in json.loads(capsys.readouterr().out)["error"]
