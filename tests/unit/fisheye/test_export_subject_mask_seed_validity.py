"""Seed validity in the subject-mask training export.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md, "An empty seed must
never become a trained absent".

The first block pins what the export writes today for sources that carry no
seed validity; those digests were captured on the export code before seed
validity existed and must not change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.shared.subject_mask_seed_validity import (
    SeedValidityError,
    check_editable_run_seed_validity,
)
from fisheye.tune import refined_subject_mask_review as review
from fisheye.utils.export_subject_mask_training_zarr import (
    export_merged_subject_mask_training_zarr,
    validate_merged_subject_mask_training_zarr,
)
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_export_subject_mask_training_zarr import (
    _write_refined_subject_source,
    _write_source_subject_zarr,
)

# Arrays whose bytes define what a training run sees.
_EXPORT_ARRAYS = (
    "subject_mask_runs/{run}/masks_roi",
    "subject_mask_runs/{run}/target_valid_channels",
    "crop_runs/{run}/roi_images",
    "crop_runs/{run}/frame_indices",
    "crop_runs/{run}/detection_source",
    "splits/train_indices",
    "splits/val_indices",
    "splits/test_indices",
    "source_index/source_dataset_idx",
    "source_index/source_frame_idx",
    "source_index/source_roi_idx",
    "source_index/source_refined_row_ids",
    "source_index/source_detect_row_index",
    "source_index/label_origin_codes",
    "source_index/supervision_mode_codes",
)
_EXPORT_ATTRS = (
    "label_schema_id", "mask_labels", "valid_channel_counts", "positive_channel_counts",
    "dense_channel_counts", "explicit_negative_channel_counts", "projection_summary",
)


def export_digest(out_path: Path, run: str = "export_run") -> str:
    root = zarr.open_group(str(out_path), mode="r", use_consolidated=False)
    digest = hashlib.sha256()
    for template in _EXPORT_ARRAYS:
        name = template.format(run=run)
        array = np.ascontiguousarray(np.asarray(root[name][:]))
        digest.update(name.encode() + b"\0" + array.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(array.shape)).encode() + b"\0" + array.tobytes())
    attrs = dict(root[f"subject_mask_runs/{run}"].attrs)
    summary = root.attrs["training_export"]["channel_supervision_summary"]
    document = {key: attrs.get(key) for key in _EXPORT_ATTRS}
    document["channel_supervision_summary"] = summary
    digest.update(json.dumps(document, sort_keys=True).encode())
    return digest.hexdigest()


def _export(source: Path, out: Path, **kwargs) -> dict:
    return export_merged_subject_mask_training_zarr(
        source, out, run_name="export_run", overwrite=True, **kwargs
    )


# --- preservation: sources without seed validity export exactly as before -------

# Captured on the export code at 80dd31a33 (origin/main), before seed validity.
PRESERVED = {
    "raw_lr_to_lr": "04b131864217ff166eea8e2d1cf40b05c17c255b381fb8a7d61921d6b21a61c1",
    "refined_lr_to_lr": "cbfe7e1adf736c857568d000fd3a245fb3f45946d1e173cef796628f5cef45d7",
    "refined_lr_to_union": "cdb66ef665401d21913f5e12c1a6bea216b58fb8c8c8f85c4355179b3bf8881f",
}


def _preserved_case(tmp_path: Path, case: str) -> Path:
    source = tmp_path / "source.zarr"
    out = tmp_path / "out.zarr"
    if case == "raw_lr_to_lr":
        _write_source_subject_zarr(source, dataset_id="ds_a", session_uuid="ds_a")
        _export(source, out, subject_label_schema="subject_v1_lr")
    else:
        _write_source_subject_zarr(source, dataset_id="ds_b", session_uuid="ds_b",
                                   include_body=True, include_swim_bladder=True)
        _write_refined_subject_source(source)
        _export(source, out, source_stage_group="refined_subject_masks_runs",
                subject_run="refined_subject_masks_001",
                subject_label_schema="subject_v1_lr" if case == "refined_lr_to_lr"
                else "subject_v1_union")
    return out


@pytest.mark.parametrize("case", sorted(PRESERVED))
def test_a_source_without_seed_validity_exports_exactly_as_before(tmp_path, case):
    out = _preserved_case(tmp_path, case)
    assert export_digest(out) == PRESERVED[case]


# --- seed validity: carried by the editable run, honoured by the export ----------

LABELS = ["subject_body", "eye_left", "eye_right", "swim_bladder"]


def _seeded_store(tmp_path: Path) -> Path:
    store = fx.make_store(tmp_path / "rec_training.zarr")
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    root.attrs.update({"dataset_id": "rec_seed", "session_uuid": "rec_seed"})
    crop = root["crop_runs"][fx.CROP_RUN]
    crop.create_array("bbox_norm_coords", data=np.zeros((5, 4), dtype=np.float32))
    intermediate = tmp_path / "seed.npz"
    fx.write_intermediate(store, intermediate)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    return store


def _seed_valid(store: Path) -> np.ndarray:
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    return np.asarray(root["subject_mask_runs/seed_001/seed_valid"][:])


def _editable(store: Path, name: str = "refined_seed_001", components=None):
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    return review.prepare_refined_subject_run(
        root, subject_run="seed_001", refined_run=name, components=components
    )[1]


def _approve_all(store: Path, name: str = "refined_seed_001") -> None:
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    parent = root["refined_subject_masks_runs"]
    for component in parent[name].attrs["mask_labels"]:
        review.apply_component_review_status(
            parent, name, parent[name], component_name=component, state="approved",
            method="manual", intended_use="training", reviewer="pytest", notes=None,
            zarr_path=store,
        )


def _export_valid(store: Path, out: Path, schema: str = "subject_v1_lr", **kwargs) -> np.ndarray:
    _export(store, out, source_stage_group=kwargs.pop("stage", "refined_subject_masks_runs"),
            subject_run=kwargs.pop("run", "refined_seed_001"), subject_label_schema=schema, **kwargs)
    validate_merged_subject_mask_training_zarr(out, expected_label_schema_id=schema)
    root = zarr.open_group(str(out), mode="r", use_consolidated=False)
    return np.asarray(root["subject_mask_runs/export_run/target_valid_channels"][:])


def test_the_editable_run_made_from_a_seed_carries_its_seed_validity(tmp_path):
    store = _seeded_store(tmp_path)
    refined = _editable(store)
    carried = np.asarray(refined.group["seed_valid"][:])
    assert np.array_equal(carried, _seed_valid(store))
    assert not carried.all() and carried.any()
    record = refined.group.attrs["seed_validity"]
    assert record["source_run"] == "seed_001" and record["components"] == LABELS
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert check_editable_run_seed_validity(root, editable_run="refined_seed_001",
                                            seed_run="seed_001")["source_run"] == "seed_001"


def test_an_editable_run_of_some_components_carries_those_columns(tmp_path):
    store = _seeded_store(tmp_path)
    refined = _editable(store, components=["swim_bladder", "subject_body"])
    expected = _seed_valid(store)[:, [3, 0]]
    assert np.array_equal(np.asarray(refined.group["seed_valid"][:]), expected)


def test_an_approved_component_exports_empty_unedited_seed_rows_as_not_valid(tmp_path):
    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    seed_valid = _seed_valid(store)
    target_valid = _export_valid(store, tmp_path / "out.zarr")
    # Every approved component, and only the rows whose seed was valid.
    assert np.array_equal(target_valid, seed_valid)
    assert not target_valid[2, 1] and not target_valid[3, 3]
    root = zarr.open_group(str(tmp_path / "out.zarr"), mode="r", use_consolidated=False)
    codes = np.asarray(root["source_index/supervision_mode_codes"][:])
    assert np.array_equal(codes != 0, seed_valid)
    (record,) = root.attrs["training_export"]["seed_validity"]
    assert record["source_run"] == "refined_seed_001"
    assert record["unsupervised_rows_by_channel"] == {
        label: int((~seed_valid[:, index]).sum()) for index, label in enumerate(LABELS)}


def test_an_empty_seed_row_a_person_drew_and_applied_exports_as_valid(tmp_path):
    store = _seeded_store(tmp_path)
    _editable(store)
    seed_valid = _seed_valid(store)
    assert not seed_valid[2, 3]  # row 2 has no swim bladder seed
    drawn = fx.disk(fx.BLADDER_XY, 4).astype(np.uint8)
    summary = review.write_refined_subject_mask_edit(
        store, refined_run="refined_seed_001", component_name="swim_bladder",
        roi_index=2, mask=drawn, expected_row_revision=0,
    )
    assert summary["ok"] is True
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    assert bool(root["refined_subject_masks_runs/refined_seed_001/edit_applied"][2, 3])
    _approve_all(store)
    target_valid = _export_valid(store, tmp_path / "out.zarr")
    expected = seed_valid.copy()
    expected[2, 3] = True
    assert np.array_equal(target_valid, expected)
    out = zarr.open_group(str(tmp_path / "out.zarr"), mode="r", use_consolidated=False)
    assert np.array_equal(np.asarray(out["subject_mask_runs/export_run/masks_roi"][2, 3]), drawn)


def test_the_union_projection_is_supervised_only_where_both_eyes_are(tmp_path):
    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    seed_valid = _seed_valid(store)
    target_valid = _export_valid(store, tmp_path / "out.zarr", schema="subject_v1_union")
    assert np.array_equal(target_valid[:, 0], seed_valid[:, 0])
    assert np.array_equal(target_valid[:, 1], seed_valid[:, 1] & seed_valid[:, 2])
    assert np.array_equal(target_valid[:, 2], seed_valid[:, 3])


def test_a_seed_run_exported_directly_supervises_only_its_valid_rows(tmp_path):
    store = _seeded_store(tmp_path)
    target_valid = _export_valid(store, tmp_path / "out.zarr", stage="subject_mask_runs", run="seed_001")
    assert np.array_equal(target_valid, _seed_valid(store))


def test_an_editable_run_from_a_seed_without_its_validity_is_refused(tmp_path):
    store = _seeded_store(tmp_path)
    refined = _editable(store)
    del refined.group["seed_valid"]
    del refined.group.attrs["seed_validity"]
    _approve_all(store)
    with pytest.raises(ValueError, match="carries no seed validity"):
        _export_valid(store, tmp_path / "out.zarr")


def test_seed_validity_changed_after_the_editable_run_was_made_is_refused(tmp_path):
    store = _seeded_store(tmp_path)
    refined = _editable(store)
    valid = np.asarray(refined.group["seed_valid"][:])
    valid[2, 1] = True
    refined.group["seed_valid"][:] = valid
    _approve_all(store)
    with pytest.raises(ValueError, match="changed after the editable run was made"):
        _export_valid(store, tmp_path / "out.zarr")
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    with pytest.raises(SeedValidityError, match="differs from the seed"):
        check_editable_run_seed_validity(root, editable_run="refined_seed_001", seed_run="seed_001")


def test_a_re_export_of_an_export_keeps_its_unsupervised_rows_unsupervised(tmp_path):
    """Review finding N2: exporting an export honours the source's target_valid_channels."""

    store = _seeded_store(tmp_path)
    _editable(store)
    _approve_all(store)
    first = _export_valid(store, tmp_path / "out1.zarr")
    assert int((~first).sum()) > 0  # empty, unedited seed rows
    export_merged_subject_mask_training_zarr(
        tmp_path / "out1.zarr", tmp_path / "out2.zarr", run_name="export_run", overwrite=True,
        source_stage_group="subject_mask_runs", subject_run="export_run", crop_run="export_run",
        subject_label_schema="subject_v1_lr",
    )
    validate_merged_subject_mask_training_zarr(tmp_path / "out2.zarr", expected_label_schema_id="subject_v1_lr")
    out1 = zarr.open_group(str(tmp_path / "out1.zarr"), mode="r", use_consolidated=False)
    out2 = zarr.open_group(str(tmp_path / "out2.zarr"), mode="r", use_consolidated=False)
    # Rows are compared through each export's own source row ids.
    def by_source_row(root, valid):
        rows = np.asarray(root["source_index/source_roi_idx"][:])
        return {int(row): tuple(valid[i]) for i, row in enumerate(rows)}

    first_rows = by_source_row(out1, first)
    second = np.asarray(out2["subject_mask_runs/export_run/target_valid_channels"][:])
    second_by_first_row = by_source_row(out2, second)
    first_by_out1_row = {i: tuple(first[i]) for i in range(first.shape[0])}
    assert second_by_first_row == first_by_out1_row
    assert int((~second).sum()) == int((~first).sum())
    assert len(first_rows) == first.shape[0]
    (record,) = out2.attrs["training_export"]["seed_validity"]
    assert record["rule"] == "supervised_only_where_source_target_valid_channels"
