"""The sanctioned retraining export: per-source selection receipts, a split by recording, promotion.

Design: docs/design/2026-12-23-sam3-retrain-export/README.md. Real writers
throughout: seeded, edited and approved stores, the real export, a real
(temporary) registry, the real registration and promotion.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.registry import promptable_mask_models as models
from fisheye.registry import training_run_inputs as inputs
from fisheye.registry.db import Registry
from fisheye.shared.training_selection_digest import (
    EXPORT_SOURCE_DIGESTS_KEY,
    SELECTION_RECEIPT_FILENAME,
    SELECTION_RECEIPT_SCHEMA,
    training_selection_digest,
    validate_selection_receipt,
)
from fisheye.tune import refined_subject_mask_review as review
from fisheye.utils import export_subject_mask_training_zarr as export_mod
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye import _retrain_export_fixtures as rx


@pytest.fixture
def stores(tmp_path: Path) -> dict[str, Path]:
    return rx.reviewed_stores(tmp_path)


@pytest.fixture
def merged(tmp_path: Path, stores: dict[str, Path]) -> Path:
    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export(stores, out)
    return out


def _open(path: Path) -> zarr.Group:
    return zarr.open_group(str(path), mode="r", use_consolidated=False)


# --- the export: split by recording --------------------------------------------------


def test_a_held_out_recording_lands_only_in_test(stores, merged) -> None:
    root = _open(merged)
    owner = np.asarray(root["source_index/source_dataset_idx"][:])
    ids = [str(value) for value in root["source_index/source_dataset_id"][:]]
    test_source = ids.index("ds_recC")
    train = np.asarray(root["splits/train_indices"][:])
    test = np.asarray(root["splits/test_indices"][:])
    assert set(test.tolist()) == set(np.nonzero(owner == test_source)[0].tolist())
    assert not set(train.tolist()) & set(np.nonzero(owner == test_source)[0].tolist())
    assert np.asarray(root["splits/val_indices"][:]).size == 0
    split = root.attrs["training_export"]["split"]
    assert split == {
        "strategy": "by_recording", "recording_rule": export_mod.RECORDING_RULE,
        "train_recordings": ["recA", "recB"], "val_recordings": [], "test_recordings": ["recC"],
        "source_recordings": ["recA", "recB", "recC"], "source_splits": ["train", "train", "test"],
    }
    assert "split_seed" not in root.attrs["training_export"]
    export_mod.validate_merged_subject_mask_training_zarr(merged, expected_label_schema_id="subject_v1_lr")


def test_a_val_recording_goes_whole_to_val(tmp_path, stores) -> None:
    out = tmp_path / "val.zarr"
    rx.export(stores, out, val_recordings=["recB"])
    root = _open(out)
    owner = np.asarray(root["source_index/source_dataset_idx"][:])
    assert sorted(np.asarray(root["splits/val_indices"][:]).tolist()) == np.nonzero(owner == 1)[0].tolist()
    assert root.attrs["training_export"]["split"]["source_splits"] == ["train", "val", "test"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"test_recordings": ["recZ"]}, "no source belongs to"),
        ({"test_recordings": ["recA", "recB", "recC"]}, "leaves no recording in train"),
        ({"test_recordings": ["recC"], "val_recordings": ["recC"]}, "both test and val"),
        ({"test_recordings": ["recC", "recC"]}, "distinct"),
        ({"split_strategy": "global_random", "test_recordings": ["recC"]}, "need split_strategy='by_recording'"),
        ({"split_strategy": "by_time"}, "Unsupported split_strategy"),
    ],
)
def test_a_split_by_recording_refuses_what_it_cannot_honour(tmp_path, stores, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        rx.export(stores, tmp_path / "out.zarr", **options)


def test_a_split_by_recording_refuses_a_store_outside_the_recording_layout(tmp_path) -> None:
    store = rx.reviewed_store(tmp_path, "loose")
    moved = tmp_path / "loose_training.zarr"
    store.rename(moved)
    with pytest.raises(ValueError, match="does not name its recording"):
        rx.export({"loose": moved}, tmp_path / "out.zarr", test_recordings=[], record_source_selection=False)


def test_the_cli_refuses_ratio_flags_with_a_split_by_recording(tmp_path, stores) -> None:
    with pytest.raises(SystemExit):
        export_mod.main([str(stores["recA"]), str(tmp_path / "out.zarr"), "--split-strategy", "by_recording",
                         "--test-ratio", "0.2"])
    assert not (tmp_path / "out.zarr").exists()


def test_the_cli_writes_a_receipt_and_a_split_by_recording(tmp_path, stores, capsys) -> None:
    out = tmp_path / "cli.zarr"
    assert export_mod.main([
        *(str(path) for path in stores.values()), str(out), "--source-stage-group", "refined_subject_masks_runs",
        "--subject-run", rx.REFINED_RUN, "--subject-label-schema", "subject_v1_lr", "--split-strategy",
        "by_recording", "--test-recording", "recC", "--record-source-selection", "--run-name", rx.EXPORT_RUN,
    ]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["export_tree_digest"] == rx.tree_digest(out)
    assert (out / SELECTION_RECEIPT_FILENAME).is_file()


# --- the export: the per-source selection receipt --------------------------------------


def test_the_export_records_each_sources_selection_digest_and_its_receipt(stores, merged) -> None:
    export = _open(merged).attrs["training_export"]
    records = export[EXPORT_SOURCE_DIGESTS_KEY]
    assert [entry["dataset_id"] for entry in records] == ["ds_recA", "ds_recB", "ds_recC"]
    for entry, (rec, store) in zip(records, stores.items()):
        splits = {"test": [0, 1, 2, 3, 4]} if rec == "recC" else {"train": [0, 1, 2, 3, 4]}
        independent = training_selection_digest(
            store, dataset_id=f"ds_{rec}", target_label_schema_id="subject_v1_lr",
            runs=[{"refined_run": rx.REFINED_RUN, "rows": [0, 1, 2, 3, 4], "splits": splits}])
        assert entry["tree_sha256"] == independent["tree_sha256"]
        assert entry["coverage"] == independent["coverage"]
        assert entry["store_path"] == str(store.resolve())
    receipt_path = merged / SELECTION_RECEIPT_FILENAME
    receipt = validate_selection_receipt(json.loads(receipt_path.read_text()))
    assert receipt["selections"] == records
    assert receipt["export_tool"] == export_mod.EXPORT_TOOL
    assert export["selection_receipt"] == {
        "path": SELECTION_RECEIPT_FILENAME, "schema": SELECTION_RECEIPT_SCHEMA,
        "sha256": mfx.sha(receipt_path)}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"subject_label_schema": "auto"}, "named explicitly"),
        ({"allow_unapproved_refined": True}, "unapproved"),
    ],
)
def test_a_recorded_selection_refuses_what_it_cannot_describe(tmp_path, stores, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        rx.export(stores, tmp_path / "out.zarr", **options)


def test_a_recorded_selection_refuses_a_seed_run_source(tmp_path, stores) -> None:
    specs = [export_mod.SubjectMergeSourceSpec(stores["recA"], subject_run="seed_001")]
    with pytest.raises(ValueError, match="refined_subject_masks_runs sources only"):
        export_mod.export_merged_subject_mask_training_zarr_from_sources(
            source_specs=specs, out_zarr=tmp_path / "out.zarr", subject_label_schema="subject_v1_lr",
            record_source_selection=True)


def test_a_recorded_selection_refuses_rows_that_are_not_the_crop_rows(tmp_path, stores) -> None:
    group = zarr.open_group(str(stores["recA"]), mode="r+", use_consolidated=False)
    ids = group[f"refined_subject_masks_runs/{rx.REFINED_RUN}/source_crop_row_ids"]
    ids[:] = np.asarray(ids[:])[::-1]
    with pytest.raises(ValueError, match="not 0..N-1"):
        rx.export(stores, tmp_path / "out.zarr")


def test_a_source_edited_while_the_export_reads_it_is_refused(tmp_path, stores, monkeypatch) -> None:
    real = export_mod._source_selections
    calls = []

    def edit_between(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # after the copy, before the digests are taken again
            masks = zarr.open_group(str(stores["recB"]), mode="r+", use_consolidated=False)[
                f"refined_subject_masks_runs/{rx.REFINED_RUN}/masks_roi"]
            row = np.asarray(masks[0]).copy()
            row[0, 0, 0] = 1 - row[0, 0, 0]
            masks[0] = row
        return real(*args, **kwargs)

    monkeypatch.setattr(export_mod, "_source_selections", edit_between)
    out = tmp_path / "out.zarr"
    with pytest.raises(ValueError, match=r"changed while the export read it \(\['ds_recB'\]\)"):
        rx.export(stores, out)
    assert not (out / SELECTION_RECEIPT_FILENAME).exists()
    with pytest.raises(ValueError, match="latest"):
        export_mod.validate_merged_subject_mask_training_zarr(out)


# --- registration and promotion of a model trained from the export ---------------------


def _register(world: dict, document: dict | None = None) -> dict:
    registry = Registry(world["registry"])
    try:
        return models.plan_and_register_promptable_mask_model(registry.conn, document or world["document"])
    finally:
        registry.close()


def _promote(world: dict) -> dict:
    conn = sqlite3.connect(str(world["registry"]))
    try:
        return models.promote_promptable_mask_model(conn, mfx.RUN_ID)
    finally:
        conn.close()


def _merged_evidence(world: dict) -> dict:
    conn = sqlite3.connect(str(world["registry"]))
    try:
        return json.loads(conn.execute(
            f"SELECT evidence_json FROM {inputs.TABLE} WHERE role = 'merged_training_zarr'").fetchone()[0])
    finally:
        conn.close()


def test_a_model_trained_from_the_export_registers_and_is_promoted(tmp_path, stores, merged) -> None:
    world = rx.registry_world(tmp_path, stores, merged)
    assert _register(world)["status"] == "awaiting_promotion"
    evidence = _merged_evidence(world)
    check = evidence[models.SOURCE_SELECTION_CHECK_KEY]
    assert check["verified"] is True and check["problems"] == []
    assert [item["unchanged_since_export"] for item in check["sources"]] == [True, True, True]
    assert evidence["lineage"]["test_only_source_dataset_ids"] == ["ds_recC"]
    result = _promote(world)
    assert result["status"] == "success"


def test_a_source_store_changed_after_export_blocks_promotion(tmp_path, stores, merged) -> None:
    world = rx.registry_world(tmp_path, stores, merged)
    drawn = fx.disk(fx.EYE_UPPER_XY, 4).astype(np.uint8)
    summary = review.write_refined_subject_mask_edit(
        stores["recA"], refined_run=rx.REFINED_RUN, component_name="eye_left", roi_index=0, mask=drawn,
        expected_row_revision=0)
    assert summary["ok"] is True
    _register(world)
    check = _merged_evidence(world)[models.SOURCE_SELECTION_CHECK_KEY]
    assert [item["unchanged_since_export"] for item in check["sources"]] == [False, True, True]
    with pytest.raises(models.PromptableMaskModelError,
                       match="source 'ds_recA': its training selection changed since export"):
        _promote(world)


def test_an_export_without_the_records_is_not_promotable(tmp_path, stores) -> None:
    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export(stores, out, record_source_selection=False)
    assert not (out / SELECTION_RECEIPT_FILENAME).exists()
    world = rx.registry_world(tmp_path, stores, out)
    _register(world)
    with pytest.raises(models.PromptableMaskModelError, match="records no per-source training-time digests"):
        _promote(world)


def test_a_source_that_is_not_a_registered_per_recording_store_is_not_promotable(tmp_path, stores, merged) -> None:
    world = rx.registry_world(tmp_path, stores, merged)
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE datasets SET artifact_kind = 'derived_analysis' WHERE dataset_id = 'ds_recB'")
    conn.commit()
    conn.close()
    _register(world)
    with pytest.raises(models.PromptableMaskModelError, match="source 'ds_recB' is not a registered per-recording"):
        _promote(world)


def test_records_that_differ_from_the_receipt_inside_the_export_are_not_promotable(tmp_path, stores, merged) -> None:
    receipt_path = merged / SELECTION_RECEIPT_FILENAME
    receipt = json.loads(receipt_path.read_text())
    receipt["selections"][0]["tree_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt))
    world = rx.registry_world(tmp_path, stores, merged)  # the digest is taken of the altered export
    _register(world)
    problems = _merged_evidence(world)[models.SOURCE_SELECTION_CHECK_KEY]["problems"]
    assert any("not the export's record" in problem for problem in problems)
    with pytest.raises(models.PromptableMaskModelError, match="per-source digests were not verified"):
        _promote(world)


def test_records_that_do_not_cover_the_exports_rows_are_not_promotable(tmp_path, stores, merged) -> None:
    root = zarr.open_group(str(merged), mode="r+", use_consolidated=False)
    export = dict(root.attrs["training_export"])
    records = json.loads(json.dumps(export[EXPORT_SOURCE_DIGESTS_KEY]))
    records[1]["coverage"]["runs"][0]["rows"] = [0, 1, 2]
    export[EXPORT_SOURCE_DIGESTS_KEY] = records
    root.attrs["training_export"] = export
    world = rx.registry_world(tmp_path, stores, merged)
    _register(world)
    problems = _merged_evidence(world)[models.SOURCE_SELECTION_CHECK_KEY]["problems"]
    assert any("does not cover the export's rows" in problem for problem in problems)
    assert any("differs from the receipt" in problem for problem in problems)
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_a_held_out_recording_that_the_export_trains_on_is_refused(tmp_path, stores, merged) -> None:
    world = rx.registry_world(tmp_path, stores, merged)
    document = mfx.manifest_copy(world, held_out_recordings=["recA"])
    document["inputs"] = world["document"]["inputs"]
    with pytest.raises(models.PromptableMaskModelError, match="recA .dataset ds_recA."):
        _register(world, document)
    assert mfx.counts(world["registry"]) == (0, 0, 0)


def test_a_held_out_recording_of_an_export_split_at_random_is_still_refused(tmp_path, stores) -> None:
    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export(stores, out, split_strategy="global_random", test_recordings=[], test_ratio=0.2)
    world = rx.registry_world(tmp_path, stores, out)
    with pytest.raises(models.PromptableMaskModelError, match="recC .dataset ds_recC."):
        _register(world)


def test_a_held_out_source_also_given_as_a_training_store_is_refused(tmp_path, stores, merged) -> None:
    world = rx.registry_world(tmp_path, stores, merged)
    document = world["document"]
    document["inputs"].append(mfx.store_input("ds_recC", stores["recC"], recorded=False))
    with pytest.raises(models.PromptableMaskModelError, match="recC .dataset ds_recC."):
        _register(world, document)
