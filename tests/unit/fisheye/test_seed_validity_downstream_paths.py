"""Seed validity on the other paths that copy or relabel masks (review finding S1).

Each path either carries a seed's per-row validity or refuses: merging raw
runs, a raw export of a run made from a seed, the mask review dataset and its
anatomy extension, and the native mask tail snapshot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared import subject_mask_seed_validity as validity
from fisheye.shared.subject_mask_component_provenance import write_subject_mask_component_provenance
from fisheye.utils.merge_subject_mask_runs import merge_subject_mask_runs
from tests.unit.fisheye.test_export_subject_mask_seed_validity import (
    _export_valid,
    _seed_valid,
    _seeded_store,
)


def test_merge_refuses_a_seed_source(tmp_path):
    store = _seeded_store(tmp_path)
    with pytest.raises(ValueError, match="does not carry per-row seed validity"):
        merge_subject_mask_runs(store, body_run="seed_001", eye_run="seed_001",
                                run_name="merged_001", apply=True)
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert "merged_001" not in root["subject_mask_runs"]


def test_a_raw_run_whose_provenance_names_a_seed_is_refused_by_the_export(tmp_path):
    store = _seeded_store(tmp_path)
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    seed = root["subject_mask_runs/seed_001"]
    copy = root["subject_mask_runs"].create_group("relabelled_001")
    for name in ("masks_roi", "available_channels", "frame_indices", "source_crop_row_ids",
                 "detection_source"):
        copy.create_array(name, data=np.asarray(seed[name][:]))
    copy.attrs.update(source_crop_run=seed.attrs["source_crop_run"], mask_labels=list(seed.attrs["mask_labels"]),
                      label_schema_id="subject_v1_lr", method="relabelled_copy")
    write_subject_mask_component_provenance(
        copy, component_name="eye_left", source_stage="subject_mask_runs", source_run="seed_001",
        source_method=str(seed.attrs["method"]), source_channels=["eye"],
        source_crop_run=str(seed.attrs["source_crop_run"]),
    )
    with pytest.raises(ValueError, match="carries no seed validity"):
        _export_valid(store, tmp_path / "out.zarr", stage="subject_mask_runs", run="relabelled_001")


# --- mask review dataset -----------------------------------------------------------


def test_the_mask_review_dataset_carries_the_seeds_validity(tmp_path):
    from tests.unit.fisheye.test_mask_review_dataset import _make_source
    from fisheye.training.mask_review_dataset import build_dataset, plan_dataset

    source = _make_source(tmp_path / "source.zarr", [11, 19, 41, 73, 89])
    root = zarr.open_group(str(source), mode="r+", use_consolidated=False)
    raw = root["subject_mask_runs/raw"]
    # The source run is a seed whose row 2 body seed is not valid.
    seed_valid = np.asarray([[True], [True], [False], [True], [True]])
    raw.create_array("seed_valid", data=seed_valid)
    raw.attrs["seed_validity_contract"] = {"array": "seed_valid"}
    plan = plan_dataset(source, count=3, subject_run="raw", pixel_policy="cached")
    output = tmp_path / "review.zarr"
    build_dataset(plan, output)
    out = zarr.open_group(str(output), mode="r", use_consolidated=False)
    rows = [row["source_mask_row"] for row in plan["rows"]]
    copied = np.asarray(out["subject_mask_runs/review_seeds/seed_valid"][:])
    assert np.array_equal(copied, seed_valid[rows])
    editable = out["refined_subject_masks_runs"]
    (name,) = [key for key in editable.group_keys()]
    assert np.array_equal(np.asarray(editable[name]["seed_valid"][:]), seed_valid[rows])


# --- native mask tail snapshot -------------------------------------------------------


def test_the_native_tail_snapshot_refuses_unsupervised_seed_rows(tmp_path):
    from fisheye.training import native_mask_tail_review as native
    from tests.unit.fisheye.native_mask_head_fixtures import build_native_store

    store = build_native_store(tmp_path / "native.zarr", with_pose=False)
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    run = root["refined_subject_masks_runs/masks"]
    labels = list(run.attrs["mask_labels"])
    rows = int(run["masks_roi"].shape[0])
    valid = np.ones((rows, len(labels)), dtype=bool)
    valid[1, labels.index("swim_bladder")] = False
    run.create_array("seed_valid", data=valid)
    run.create_array("edit_applied", data=np.zeros_like(valid))
    run.attrs["seed_validity"] = {
        "schema": validity.EDITABLE_SEED_VALIDITY_SCHEMA, "array": "seed_valid", "components": labels,
        "seed_valid_sha256": validity._array_sha256(valid),
    }
    with pytest.raises(ValueError, match="nobody drew and applied them"):
        native.read_native_source(store, mask_run="masks", head_source="masks")


def test_the_anatomy_extension_carries_the_source_runs_seed_validity(tmp_path):
    from tests.unit.fisheye.test_mask_review_dataset import _add_anatomy_source, _make_source
    from fisheye.training.mask_review_components import add_anatomy_review_components
    from fisheye.training.mask_review_dataset import build_dataset, plan_dataset

    source = _make_source(tmp_path / "source.zarr", [11, 19, 41, 73, 89])
    _add_anatomy_source(source)
    root = zarr.open_group(str(source), mode="r+", use_consolidated=False)
    run = root["refined_subject_masks_runs/anatomy"]
    labels = list(run.attrs["mask_labels"])
    # Source row 0 is crop row 2; its swim bladder seed is not valid and was not edited.
    valid = np.ones((5, 4), dtype=bool)
    valid[0, 3] = False
    run.create_array("seed_valid", data=valid)
    run.create_array("edit_applied", data=np.zeros_like(valid))
    run.attrs["seed_validity"] = {
        "schema": validity.EDITABLE_SEED_VALIDITY_SCHEMA, "array": "seed_valid", "components": labels,
        "seed_valid_sha256": validity._array_sha256(valid),
    }
    output = tmp_path / "review.zarr"
    build_dataset(plan_dataset(source, count=3, subject_run="raw", pixel_policy="cached"), output)
    add_anatomy_review_components(output)
    out = zarr.open_group(str(output), mode="r", use_consolidated=False)
    carried = np.asarray(out["refined_subject_masks_runs/review_anatomy_masks/seed_valid"][:])
    crop_rows = [int(v) for v in np.asarray(run["source_crop_row_ids"][:])]
    picked = [row["source_crop_row"] for row in zarr.open_group(str(output), mode="r").attrs["plan"]["rows"]]
    expected = np.stack([valid[crop_rows.index(row), 1:] for row in picked])
    assert np.array_equal(carried, expected)
    assert not carried.all()
