"""Mask review tasks on a seeded training store: the recording they are filed under, and empty-seed rows first.

A store built by the training_store chain carries an opaque ``recording_id``
(a source hash) beside the readable ``recording_name``. Every other labeling
task on such a store is filed under the name, so mask tasks must be too. Rows
whose seed left the component empty go into their own task ahead of the rest.
The stores here are made by the chain's own code, the real infer script's
intermediate format, the real seed writer and the real editable-run writer.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import zarr

from fisheye.labeling.selection import __main__ as cli
from fisheye.labeling.selection.mask_plan import MaskSelectionPolicy, plan_mask_selection
from fisheye.labeling.selection.mask_source import open_mask_selection_source
from fisheye.labeling.selection.mask_tasks import mask_task_manifest
from fisheye.labeling.selection.record import selection_digest, write_selection_record
from fisheye.labeling.web_manifests import _parse_task_manifest
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye import test_training_store_chain as chain_fixtures
from tests.unit.fisheye.test_mask_source_training_store_frames import _disk
from tests.unit.fisheye.test_training_store_chain import (  # noqa: F401  (fixtures)
    _node_scratch_outside_tmp,
    no_registry,
)

SEED, EDITABLE = "seed_001", "refined_seed_001"


def _seeded_store(tmp_path, monkeypatch, *, one_eye_rows=()):
    """The chain up to crops, then a seed; rows in ``one_eye_rows`` get one eye only, so both eyes stay empty."""

    store, _ = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)
    chain_fixtures._add_crops(store, tmp_path)
    fx.declare_pixel_contract(store, chain_fixtures.CROP_RUN)  # the seed writer needs a named contract
    crop = zarr.open_group(str(store), mode="r", use_consolidated=False)["crop_runs"][chain_fixtures.CROP_RUN]
    rows, size = int(crop["roi_images"].shape[0]), int(crop["roi_images"].shape[1])
    body, bladder = _disk((7, 8), 7, size), _disk((4, 8), 1.5, size)
    upper, lower = _disk((12, 6), 1.2, size), _disk((12, 10), 1.2, size)
    plan = {
        row: {"fish": [(body, 0.9)],
              "eye": [(upper, 0.8)] if row in one_eye_rows else [(upper, 0.8), (lower, 0.8)],
              "swim bladder": [(bladder, 0.9)]}
        for row in range(rows)
    }
    intermediate = tmp_path / "seed.npz"
    fx.write_intermediate(store, intermediate, plan=plan, rows_crop_run=chain_fixtures.CROP_RUN)
    seed_mod.seed_subject_masks_promptable(
        store, **fx.seed_kwargs(store, intermediate, crop_run=chain_fixtures.CROP_RUN))
    prepare_mod.prepare_refined_subject_mask_run(store, subject_run=SEED, refined_run=EDITABLE)
    return store


def _plan(store, tmp_path, component, extra=()):
    record, tasks = tmp_path / f"{component}.selection.json", tmp_path / f"{component}.tasks.json"
    assert cli.main([
        "plan-masks", "--source", str(store), "--subject-run", SEED, "--component", component,
        "--count", "3", "--no-swim-bouts", "--refined-run", EDITABLE, "--assignees", "labeler-a",
        "--priority", "50", "--output", str(record), "--tasks-output", str(tasks), *extra,
    ]) == 0
    return json.loads(record.read_text()), json.loads(tasks.read_text())["tasks"], tasks


def test_tasks_on_a_chain_store_are_filed_under_the_recording_name(tmp_path, monkeypatch, no_registry, capsys):
    store = _seeded_store(tmp_path, monkeypatch)
    # The base importer copies these two from the recording manifest
    # (import_sampled_training_pynvvc); the chain fixture has no manifest, so
    # they are set here with the values a November store carries.
    name, opaque = "2026_11_05_17_58_18_Cam2010094", "source_recording_" + "e1" * 32
    zarr.open_group(str(store), mode="r+", use_consolidated=False).attrs.update(
        recording_name=name, recording_id=opaque)

    record, (task,), _ = _plan(store, tmp_path, "eye_left")
    assert record["source"]["recording_id"] == opaque  # the record's identity is unchanged
    assert record["source"]["recording_name"] == name
    assert task["recording_id"] == name
    assert name in task["title"] and opaque not in task["title"]
    assert name in task["task_id"] and opaque not in task["task_id"]


def test_a_store_without_a_recording_name_keeps_its_recording_id(tmp_path):
    store = fx.make_store(tmp_path / "rec_training.zarr")
    zarr.open_group(str(store), mode="r+", use_consolidated=False).attrs.update(
        zarr_purpose="training", recording_id="rec")
    intermediate = tmp_path / "s.npz"
    fx.write_intermediate(store, intermediate)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    source = open_mask_selection_source(store, SEED)
    assert source.identity["recording_id"] == "rec" and source.identity["recording_name"] == "rec"
    record = plan_mask_selection(source, MaskSelectionPolicy(count=2, full_bouts=0, use_swim_bouts=False))
    (task,) = mask_task_manifest(record, record_path=tmp_path / "selection.json")["tasks"]
    assert task["recording_id"] == "rec"


def test_a_record_written_before_the_name_existed_still_builds_its_task(tmp_path, monkeypatch, no_registry):
    store = _seeded_store(tmp_path, monkeypatch)
    record = plan_mask_selection(
        open_mask_selection_source(store, SEED),
        MaskSelectionPolicy(component="eye_left", count=3, full_bouts=0, use_swim_bouts=False),
    )
    old = json.loads(json.dumps(record))
    opaque = old["source"].pop("recording_name") and old["source"]["recording_id"]
    old["selection_digest"] = selection_digest(old)
    (task,) = mask_task_manifest(old, record_path=tmp_path / "selection.json")["tasks"]
    assert task["recording_id"] == opaque


def test_empty_seed_rows_get_their_own_task_ahead_of_the_rest(tmp_path, monkeypatch, no_registry, capsys):
    store = _seeded_store(tmp_path, monkeypatch, one_eye_rows=(1,))
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    labels = list(root[f"refined_subject_masks_runs/{EDITABLE}"].attrs["mask_labels"])
    seed_valid = np.asarray(root[f"refined_subject_masks_runs/{EDITABLE}/seed_valid"][:])
    assert seed_valid[:, labels.index("eye_left")].tolist() == [True, False, True]  # the seed left row 1 empty

    _, tasks, path = _plan(store, tmp_path, "eye_left", ["--split-empty-seed"])
    draw, rest = tasks
    assert draw["scope"]["target_roi_indices"] == [1] and rest["scope"]["target_roi_indices"] == [0, 2]
    assert draw["priority"] == 70 and rest["priority"] == 50
    assert draw["title"].startswith("Draw missing eye_left · 1 rows · ")
    # The note names the two ways to finish a row: draw the part, or mark it absent.
    assert draw["notes"] == (
        "The model left eye_left empty on these rows. Draw it, or mark it absent if the part cannot "
        "be seen; a row neither drawn nor marked absent is not used as a label."
    )
    assert "save without drawing" not in draw["notes"] and "notes" not in rest
    assert draw["task_id"].endswith("-missing") and rest["task_id"].endswith("-seeded")
    assert draw["task_id"] != rest["task_id"]
    for task in tasks:
        assert task["assignee_user"] == "labeler-a"
        assert task["run_name"] == EDITABLE and task["scope"]["refined_run"] == EDITABLE
    # The labeling import reads both.
    assert [item["task_id"] for item in _parse_task_manifest(str(path))] == [draw["task_id"], rest["task_id"]]

    # A component the seed filled everywhere keeps its one ordinary task, as without the option.
    _, (body,), _ = _plan(store, tmp_path, "subject_body", ["--split-empty-seed"])
    assert body["scope"]["target_roi_indices"] == [0, 1, 2] and body["priority"] == 50
    assert not body["task_id"].endswith(("-missing", "-seeded")) and "notes" not in body


def test_a_row_that_was_drawn_and_applied_is_no_longer_missing(tmp_path, monkeypatch, no_registry, capsys):
    store = _seeded_store(tmp_path, monkeypatch, one_eye_rows=(1,))
    run = zarr.open_group(str(store), mode="r+", use_consolidated=False)[f"refined_subject_masks_runs/{EDITABLE}"]
    column = list(run.attrs["mask_labels"]).index("eye_left")
    edited = np.asarray(run["edit_applied"][:])
    edited[1, column] = True
    run["edit_applied"][:] = edited
    _, (task,), _ = _plan(store, tmp_path, "eye_left", ["--split-empty-seed"])
    assert task["scope"]["target_roi_indices"] == [0, 1, 2]


def test_a_row_marked_absent_is_no_longer_missing(tmp_path, monkeypatch, no_registry, capsys):
    from fisheye.shared.subject_mask_seed_validity import write_marked_absent

    store = _seeded_store(tmp_path, monkeypatch, one_eye_rows=(1,))
    run = zarr.open_group(str(store), mode="r+", use_consolidated=False)[f"refined_subject_masks_runs/{EDITABLE}"]
    column = list(run.attrs["mask_labels"]).index("eye_left")
    mask = np.asarray(run["masks_roi"][1, column])
    assert not mask.any()
    write_marked_absent(run, component_name="eye_left", rows=[1], masks=mask[np.newaxis], flags=[True])
    _, (task,), _ = _plan(store, tmp_path, "eye_left", ["--split-empty-seed"])
    assert task["scope"]["target_roi_indices"] == [0, 1, 2]


def test_the_note_for_the_body_does_not_offer_the_absent_mark(tmp_path, monkeypatch, no_registry):
    store = _seeded_store(tmp_path, monkeypatch, one_eye_rows=(1,))
    record = plan_mask_selection(
        open_mask_selection_source(store, SEED),
        MaskSelectionPolicy(component="subject_body", count=3, full_bouts=0, use_swim_bouts=False),
    )
    draw, _rest = mask_task_manifest(
        record, record_path=tmp_path / "s.json", refined_run=EDITABLE, empty_seed_rows=[1])["tasks"]
    assert draw["notes"] == (
        "The model left subject_body empty on these rows. Draw it; a row that is not drawn is not used as a label."
    )


def test_without_the_option_the_task_is_unchanged(tmp_path, monkeypatch, no_registry, capsys):
    store = _seeded_store(tmp_path, monkeypatch, one_eye_rows=(1,))
    _, (task,), _ = _plan(store, tmp_path, "eye_left")
    assert task["scope"]["target_roi_indices"] == [0, 1, 2] and "notes" not in task


def test_the_split_is_refused_with_parts_or_rows_outside_the_selection(tmp_path, monkeypatch, no_registry):
    store = _seeded_store(tmp_path, monkeypatch, one_eye_rows=(1,))
    record = plan_mask_selection(
        open_mask_selection_source(store, SEED),
        MaskSelectionPolicy(component="eye_left", count=3, full_bouts=0, use_swim_bouts=False),
    )
    with pytest.raises(ValueError, match="not combined"):
        mask_task_manifest(record, record_path=tmp_path / "s.json", refined_run=EDITABLE, parts=2, empty_seed_rows=[1])
    with pytest.raises(ValueError, match="not in the selection"):
        mask_task_manifest(record, record_path=tmp_path / "s.json", refined_run=EDITABLE, empty_seed_rows=[7])
    with pytest.raises(ValueError, match="needs --tasks-output and --refined-run"):
        cli.main(["plan-masks", "--source", str(store), "--subject-run", SEED, "--component", "eye_left",
                  "--count", "3", "--no-swim-bouts", "--output", str(tmp_path / "r.json"), "--split-empty-seed"])
