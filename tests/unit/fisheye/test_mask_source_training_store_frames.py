"""Mask selection sources on training stores: frame identity compared array by array (review finding M2).

On a training store the crop run's ``frame_indices`` are store-local rows and
its ``source_acquisition_frame_index`` holds acquisition frames; a seed run
carries both. ``open_mask_selection_source`` compares each array the mask run
carries with the crop's array of the same meaning, and keeps ``frames``,
``frame_array`` and ``frame_identity_digest`` chosen as before.
"""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from fisheye.labeling.selection.mask_plan import MaskSelectionPolicy, plan_mask_selection
from fisheye.labeling.selection.mask_source import open_mask_selection_source
from fisheye.labeling.selection.mask_tasks import mask_task_manifest
from fisheye.labeling.selection.record import write_selection_record
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.utils import prepare_refined_subject_mask_run as prepare_mod
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye import test_training_store_chain as chain_fixtures
from tests.unit.fisheye.test_training_store_chain import (  # noqa: F401  (fixtures)
    _node_scratch_outside_tmp,
    no_registry,
)

# Captured with open_mask_selection_source before this change, on the cam96-shaped
# store below (a seed whose run has frame_indices and no acquisition array).
CAM96_GOLDEN = {
    "frames": [100, 101, 102, 103, 104],
    "frame_array": "frame_indices",
    "frame_identity_digest": "1c24f5eb248b475d5b6596383bcd14c60e878e1f4f24f1cf9cb21c7113258c37",
    "crop_row_identity_digest": "281b02b10f5f4997e5bf8c93343e6f2aa8bc81ffad6d6813c593181ebceda12a",
}


def _disk(center_xy, radius, size):
    ys, xs = np.mgrid[0:size, 0:size]
    return (xs - center_xy[0]) ** 2 + (ys - center_xy[1]) ** 2 <= radius**2


def _training_store_with_seed(tmp_path, monkeypatch):
    """The real training_store chain up to crops, then the real infer script and seed writer."""

    store, _ = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)
    chain_fixtures._add_crops(store, tmp_path)
    fx.declare_pixel_contract(store, chain_fixtures.CROP_RUN)  # the seed writer needs a named contract
    crop = zarr.open_group(str(store), mode="r", use_consolidated=False)["crop_runs"][chain_fixtures.CROP_RUN]
    rows, size = int(crop["roi_images"].shape[0]), int(crop["roi_images"].shape[1])
    body, bladder = _disk((7, 8), 7, size), _disk((4, 8), 1.5, size)
    upper, lower = _disk((12, 6), 1.2, size), _disk((12, 10), 1.2, size)
    plan = {row: {"fish": [(body, 0.9)], "eye": [(upper, 0.8), (lower, 0.8)],
                  "swim bladder": [(bladder, 0.9)]} for row in range(rows)}
    intermediate = tmp_path / "seed.npz"
    fx.write_intermediate(store, intermediate, plan=plan, rows_crop_run=chain_fixtures.CROP_RUN)
    seed_mod.seed_subject_masks_promptable(
        store, **fx.seed_kwargs(store, intermediate, crop_run=chain_fixtures.CROP_RUN))
    return store


def test_a_seed_on_a_training_store_opens_and_builds_mask_tasks(tmp_path, monkeypatch, no_registry):
    store = _training_store_with_seed(tmp_path, monkeypatch)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    crop = root["crop_runs"][chain_fixtures.CROP_RUN]
    seed = root["subject_mask_runs/seed_001"]
    # The shape that failed: store-local crop frames, acquisition frames on both runs.
    assert crop["frame_indices"][:].tolist() == [0, 1, 2]
    assert crop["source_acquisition_frame_index"][:].tolist() == [0, 5, 10]
    assert seed["source_acquisition_frame_index"][:].tolist() == [0, 5, 10]
    assert seed["frame_indices"][:].tolist() == [0, 1, 2]

    source = open_mask_selection_source(store, "seed_001")
    assert source.identity["frame_array"] == "source_acquisition_frame_index"
    assert source.frames.tolist() == [0, 5, 10]
    assert source.editable is True

    # The end: an editable run and a mask task on it.
    prepare_mod.prepare_refined_subject_mask_run(store, subject_run="seed_001", refined_run="refined_seed_001")
    record = plan_mask_selection(source, MaskSelectionPolicy(count=3, full_bouts=0, use_swim_bouts=False))
    record_path = write_selection_record(record, tmp_path / "selection.json")
    manifest = mask_task_manifest(record, record_path=record_path, refined_run="refined_seed_001")
    (task,) = manifest["tasks"]
    assert task["scope"]["subject_run"] == "seed_001"
    assert task["scope"]["refined_run"] == "refined_seed_001"
    assert sorted(task["scope"]["target_roi_indices"]) == [0, 1, 2]


def test_a_training_store_seed_whose_acquisition_frames_disagree_is_refused(tmp_path, monkeypatch, no_registry):
    store = _training_store_with_seed(tmp_path, monkeypatch)
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    root["subject_mask_runs/seed_001/source_acquisition_frame_index"][1] = 6
    with pytest.raises(ValueError, match="frame identities differ"):
        open_mask_selection_source(store, "seed_001")


def _cam96_store(tmp_path):
    store = fx.make_store(tmp_path / "rec_training.zarr")
    zarr.open_group(str(store), mode="r+", use_consolidated=False).attrs.update(
        zarr_purpose="training", recording_id="rec")
    intermediate = tmp_path / "s.npz"
    fx.write_intermediate(store, intermediate)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    return store


def test_a_cam96_shaped_seed_keeps_its_frames_and_digest(tmp_path):
    store = _cam96_store(tmp_path)
    run = zarr.open_group(str(store), mode="r", use_consolidated=False)["subject_mask_runs/seed_001"]
    assert "source_acquisition_frame_index" not in run
    source = open_mask_selection_source(store, "seed_001")
    assert {
        "frames": source.frames.tolist(),
        "frame_array": source.identity["frame_array"],
        "frame_identity_digest": source.identity["frame_identity_digest"],
        "crop_row_identity_digest": source.identity["crop_row_identity_digest"],
    } == CAM96_GOLDEN


def test_an_analysis_shaped_run_with_acquisition_frames_still_compares_with_crop_frames(tmp_path):
    """No crop acquisition array: the crop's frame_indices are acquisition frames (analysis zarrs)."""

    store = _cam96_store(tmp_path)
    run = zarr.open_group(str(store), mode="r+", use_consolidated=False)["subject_mask_runs/seed_001"]
    run.create_array("source_acquisition_frame_index", data=np.asarray(run["frame_indices"][:], dtype=np.int64))
    source = open_mask_selection_source(store, "seed_001")
    assert source.identity["frame_array"] == "source_acquisition_frame_index"
    assert source.identity["frame_identity_digest"] == CAM96_GOLDEN["frame_identity_digest"]
    run["source_acquisition_frame_index"][0] = 7
    with pytest.raises(ValueError, match="frame identities differ"):
        open_mask_selection_source(store, "seed_001")
