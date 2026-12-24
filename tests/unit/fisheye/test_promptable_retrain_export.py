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


NO_CONVERSION_REASON = (
    "merged export 'set_merged': no declared, verified COCO conversion (training_data_export input) names it "
    "by tree digest; a model trained through the conversion must record it")
CONVERSION_REASON = (
    "training_data_export/coco_conversion is the COCO conversion of merged export 'set_merged': a model trained "
    "through the conversion cannot be promoted yet (its content is not compared with the export)")


def _not_promotable_because(world: dict) -> list[str]:
    conn = sqlite3.connect(str(world["registry"]))
    try:
        metadata = json.loads(conn.execute(
            "SELECT metadata_json FROM training_models WHERE run_id = ?", (mfx.RUN_ID,)).fetchone()[0])
    finally:
        conn.close()
    return metadata["not_promotable_because"]


def _assert_every_check_verified(world: dict) -> None:
    evidence = _merged_evidence(world)
    check = evidence[models.SOURCE_SELECTION_CHECK_KEY]
    assert check["verified"] is True and check["problems"] == []
    assert check["content"]["compared"] is True and check["content"]["equal"] is True
    assert [item["unchanged_since_export"] for item in check["sources"]] == [True, True, True]
    lineage = evidence["lineage"]
    assert lineage["splits_partition_rows"] and lineage["splits_match_records"] and lineage["splits_match_strategy"]
    assert len(lineage["test_only_source_dataset_ids"]) == 1  # recC: held out, not a trained input


@pytest.mark.parametrize("convert", [False, True])
def test_a_model_trained_from_the_export_registers_verified_and_is_refused_only_by_the_conversion_rule(
        tmp_path, stores, merged, convert) -> None:
    """No promptable model is promotable in this version (models.NO_PROMOTION_YET)."""

    world = rx.registry_world(tmp_path, stores, merged, convert=convert)
    assert _register(world)["status"] == "awaiting_promotion"
    _assert_every_check_verified(world)
    expected = CONVERSION_REASON if convert else NO_CONVERSION_REASON
    assert _not_promotable_because(world) == [expected]
    with pytest.raises(models.PromptableMaskModelError) as refused:
        _promote(world)
    assert str(refused.value) == f"model {mfx.RUN_ID!r} cannot be promoted: {expected}"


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


# --- review of PR #653: each reproduction, now refused --------------------------------


def _rw(path: Path) -> zarr.Group:
    return zarr.open_group(str(path), mode="r+", use_consolidated=False)


def _rewrite_records(merged: Path, change) -> None:
    """Change the export's per-source records and its receipt alike (the receipt sha follows)."""

    import hashlib

    root = _rw(merged)
    export = dict(root.attrs["training_export"])
    records = json.loads(json.dumps(export[EXPORT_SOURCE_DIGESTS_KEY]))
    records = change(records) or records
    receipt_path = merged / SELECTION_RECEIPT_FILENAME
    receipt = json.loads(receipt_path.read_text())
    receipt["selections"] = records
    text = json.dumps(receipt)
    receipt_path.write_text(text)
    export[EXPORT_SOURCE_DIGESTS_KEY] = records
    export["selection_receipt"] = {**export["selection_receipt"], "sha256": hashlib.sha256(text.encode()).hexdigest()}
    root.attrs["training_export"] = export


def _problems(world: dict) -> list[str]:
    return _merged_evidence(world)[models.SOURCE_SELECTION_CHECK_KEY]["problems"]


def test_a_recorded_export_refuses_a_crop_run_other_than_the_runs_own(tmp_path, stores) -> None:
    """Must-fix 1: --crop-run X with receipts exported X's pixels under a digest of the run's own crop run."""

    for store in stores.values():
        crops = _rw(store)["crop_runs"]
        own = crops[fx.CROP_RUN]
        other = crops.create_group("crop_other")
        other.attrs.update(dict(own.attrs))
        for name, array in own.arrays():
            values = np.asarray(array[:])
            other.create_array(name, data=255 - values if name == "roi_images" else values)
    specs = [export_mod.SubjectMergeSourceSpec(path, subject_run=rx.REFINED_RUN, crop_run="crop_other",
                                               stage_group="refined_subject_masks_runs") for path in stores.values()]
    with pytest.raises(ValueError, match="not the run's own crop run"):
        export_mod.export_merged_subject_mask_training_zarr_from_sources(
            source_specs=specs, out_zarr=tmp_path / "o.zarr", subject_label_schema="subject_v1_lr",
            run_name=rx.EXPORT_RUN, split_strategy="by_recording", test_recordings=["recC"],
            record_source_selection=True)


def test_registration_compares_the_crop_run_the_export_read(tmp_path, stores, merged) -> None:
    root = _rw(merged)
    export = dict(root.attrs["training_export"])
    export["source_crop_runs"] = ["crop_other"] * 3
    root.attrs["training_export"] = export
    world = rx.registry_world(tmp_path, stores, merged)
    _register(world)
    assert any("the digest covers crop run 'crop_001'; the export read 'crop_other'" in item
               for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_one_recording_under_two_folders_and_ids_cannot_be_held_out_while_trained(tmp_path, stores) -> None:
    """Must-fix 2a: recC (test) and recC_v2 (train) share a registry recording_id."""

    import shutil

    copy = rx.store_path(tmp_path, "recC_v2")
    copy.parent.mkdir(parents=True)
    shutil.copytree(stores["recC"], copy)
    _rw(copy).attrs.update({"dataset_id": "ds_recC_v2", "session_uuid": "ds_recC_v2"})
    both = {**stores, "recC_v2": copy}
    out = tmp_path / "datasets" / "set_merged.zarr"
    assert rx.export(both, out)["split"]["source_splits"] == ["train", "train", "test", "train"]
    world = rx.registry_world(tmp_path, both, out)
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE datasets SET recording_id = 'recording-uid-C' WHERE dataset_id IN ('ds_recC', 'ds_recC_v2')")
    conn.commit()
    conn.close()
    with pytest.raises(models.PromptableMaskModelError, match="recording-uid-C .dataset ds_recC_v2."):
        _register(world)
    assert mfx.counts(world["registry"]) == (0, 0, 0)


def test_two_stores_under_one_dataset_id_cannot_pass_as_held_out(tmp_path, stores) -> None:
    """Must-fix 2b: without receipts, a dataset id with train rows elsewhere is not test-only."""

    import shutil

    copy = tmp_path / "recordings" / "recC_v2" / "zarr" / "recC_training.zarr"
    copy.parent.mkdir(parents=True)
    shutil.copytree(stores["recC"], copy)
    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export({**stores, "recC_v2": copy}, out, record_source_selection=False)
    assert models.merged_export_lineage(out)["test_only_source_dataset_ids"] == []
    world = rx.registry_world(tmp_path, stores, out)
    with pytest.raises(models.PromptableMaskModelError, match="recC .dataset ds_recC."):
        _register(world)


def test_a_recording_in_val_is_not_held_out(tmp_path, stores) -> None:
    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export(stores, out, val_recordings=["recB"])
    world = rx.registry_world(tmp_path, stores, out)
    document = mfx.manifest_copy(world, held_out_recordings=["recB"])
    document["inputs"] = world["document"]["inputs"]
    with pytest.raises(models.PromptableMaskModelError, match="recB .dataset ds_recB."):
        _register(world, document)


def test_an_export_whose_masks_were_altered_is_not_promotable(tmp_path, stores, merged) -> None:
    """Should-fix 3: masks zeroed and every row set valid, then re-hashed."""

    masks = _rw(merged)[f"subject_mask_runs/{rx.EXPORT_RUN}/masks_roi"]
    masks[0] = np.zeros_like(masks[0])
    _rw(merged)[f"subject_mask_runs/{rx.EXPORT_RUN}/target_valid_channels"][:] = True
    # The converter refuses this export too (its counts no longer validate), so none is declared.
    world = rx.registry_world(tmp_path, stores, merged, convert=False)
    _register(world)
    check = _merged_evidence(world)[models.SOURCE_SELECTION_CHECK_KEY]
    assert check["content"]["compared"] is True and check["content"]["equal"] is False
    assert any("masks differ" in item for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_a_receipt_written_by_hand_for_an_old_export_is_not_promotable(tmp_path, stores) -> None:
    import hashlib

    from fisheye.shared.training_selection_digest import build_selection_receipt

    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export(stores, out, record_source_selection=False)
    selections = [{"dataset_id": f"ds_{rec}", "store_path": str(path), **training_selection_digest(
        path, dataset_id=f"ds_{rec}", target_label_schema_id="subject_v1_lr",
        runs=[{"refined_run": rx.REFINED_RUN, "rows": list(range(5))}])} for rec, path in stores.items()]
    receipt = build_selection_receipt(selections, export_tool="by hand", created_at_utc="x")
    text = json.dumps(receipt)
    (out / SELECTION_RECEIPT_FILENAME).write_text(text)
    root = _rw(out)
    export = dict(root.attrs["training_export"])
    export[EXPORT_SOURCE_DIGESTS_KEY] = receipt["selections"]
    export["selection_receipt"] = {"path": SELECTION_RECEIPT_FILENAME, "schema": SELECTION_RECEIPT_SCHEMA,
                                   "sha256": hashlib.sha256(text.encode()).hexdigest()}
    root.attrs["training_export"] = export
    world = rx.registry_world(tmp_path, stores, out)
    _register(world)
    assert any("written by 'by hand'" in item for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_splits_that_overlap_are_refused(tmp_path, stores, merged) -> None:
    """Should-fix 3: train_indices overlapping test; recC is then trained, so it cannot be held out."""

    _rw(merged)["splits"].create_array("train_indices", data=np.arange(15), overwrite=True)
    assert models.merged_export_lineage(merged)["splits_partition_rows"] is False
    world = rx.registry_world(tmp_path, stores, merged, convert=False)  # the converter refuses it too
    with pytest.raises(models.PromptableMaskModelError, match="recC .dataset ds_recC."):
        _register(world)
    document = mfx.manifest_copy(world, held_out_recordings=["recZ"])
    document["inputs"] = world["document"]["inputs"]
    _register(world, document)
    assert any("do not partition" in item for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_an_edit_after_the_first_digest_and_before_the_reads_is_refused(tmp_path, stores, monkeypatch) -> None:
    """Should-fix 4: the first digest is taken before approval, validity or edits are read."""

    real = export_mod._resolve_source_spec
    done = []

    def edit_first(*args, **kwargs):
        if not done:
            done.append(1)
            assert review.write_refined_subject_mask_edit(
                stores["recA"], refined_run=rx.REFINED_RUN, component_name="eye_left", roi_index=2,
                mask=fx.disk(fx.EYE_UPPER_XY, 3).astype(np.uint8), expected_row_revision=0)["ok"]
            _approve_all_again(stores["recA"])
        return real(*args, **kwargs)

    monkeypatch.setattr(export_mod, "_resolve_source_spec", edit_first)
    out = tmp_path / "o.zarr"
    with pytest.raises(ValueError, match=r"changed while the export read it \(\['ds_recA'\]\)"):
        rx.export(stores, out)


def _approve_all_again(store: Path) -> None:
    from tests.unit.fisheye.test_export_subject_mask_seed_validity import _approve_all

    _approve_all(store, rx.REFINED_RUN)


def test_approval_withdrawn_after_the_first_digest_is_refused(tmp_path, stores, monkeypatch) -> None:
    real = export_mod._resolve_source_spec
    done = []

    def unapprove_first(*args, **kwargs):
        if not done:
            done.append(1)
            group = _rw(stores["recA"])[f"refined_subject_masks_runs/{rx.REFINED_RUN}"]
            reviews = dict(group.attrs["component_review_statuses"])
            reviews["eye_left"] = {**reviews["eye_left"], "state": "needs_review"}
            group.attrs["component_review_statuses"] = reviews
        return real(*args, **kwargs)

    monkeypatch.setattr(export_mod, "_resolve_source_spec", unapprove_first)
    with pytest.raises(ValueError, match="'eye_left' is not approved"):
        rx.export(stores, tmp_path / "o.zarr")


def test_registration_requires_the_receipt_to_record_every_available_component_approved(
        tmp_path, stores, merged) -> None:
    def unapprove(records):
        records[0]["coverage"]["runs"][0]["review_states"]["eye_left"] = "needs_review"

    _rewrite_records(merged, unapprove)
    world = rx.registry_world(tmp_path, stores, merged)
    _register(world)
    assert any("['eye_left'] as not approved at export" in item for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_reordered_records_are_not_promotable(tmp_path, stores, merged) -> None:
    _rewrite_records(merged, lambda records: [records[1], records[0], records[2]])
    world = rx.registry_world(tmp_path, stores, merged)
    _register(world)
    assert any("do not name the export's sources in order" in item for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_records_for_another_label_schema_are_not_promotable(tmp_path, stores, merged) -> None:
    def other_schema(records):
        for record in records:
            record["coverage"]["target_label_schema_id"] = "subject_v1_union"

    _rewrite_records(merged, other_schema)
    world = rx.registry_world(tmp_path, stores, merged)
    _register(world)
    assert any("for another label schema" in item for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_a_source_registered_elsewhere_after_registration_is_not_promotable(tmp_path, stores, merged) -> None:
    """Should-fix 5: missing at registration, then registered at an unrelated empty folder."""

    world = rx.registry_world(tmp_path, stores, merged)
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("DELETE FROM datasets WHERE dataset_id = 'ds_recB'")
    conn.commit()
    conn.close()
    _register(world)
    other = tmp_path / "recordings" / "recZ" / "zarr" / "z.zarr"
    other.mkdir(parents=True)
    mfx.insert_dataset(world["registry"], "ds_recB", other, kind="source_recording", use="training")
    with pytest.raises(models.PromptableMaskModelError,
                       match="'ds_recB' is not registered at the path whose selection registration verified"):
        _promote(world)


def test_a_source_moved_in_the_registry_after_registration_is_not_promotable(tmp_path, stores, merged) -> None:
    world = rx.registry_world(tmp_path, stores, merged)
    _register(world)
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE datasets SET zarr_path = ? WHERE dataset_id = 'ds_recB'", (str(tmp_path / "elsewhere"),))
    conn.commit()
    conn.close()
    with pytest.raises(models.PromptableMaskModelError, match="'ds_recB' is not registered at the path"):
        _promote(world)


def test_a_model_declaring_its_conversion_records_the_link_and_is_not_promotable(tmp_path, stores, merged) -> None:
    """Decision (review of PR #653, second round): nothing trained through the conversion is promoted yet."""

    world = rx.registry_world(tmp_path, stores, merged, convert=True)
    _register(world)
    conn = sqlite3.connect(str(world["registry"]))
    evidence = json.loads(conn.execute(
        f"SELECT evidence_json FROM {inputs.TABLE} WHERE role = 'training_data_export'").fetchone()[0])
    conn.close()
    assert evidence[models.COCO_CONVERSION_KEY]["verified"] is True
    assert evidence[models.COCO_CONVERSION_KEY]["names_merged_input"] == "set_merged"
    with pytest.raises(models.PromptableMaskModelError,
                       match="a model trained through the conversion cannot be promoted yet"):
        _promote(world)


def test_a_conversion_of_another_export_is_refused_at_registration(tmp_path, stores, merged) -> None:
    other = tmp_path / "datasets" / "other.zarr"
    rx.export(stores, other, test_recordings=["recB"])
    world = rx.registry_world(tmp_path, stores, merged)
    world["document"]["inputs"].append(rx.conversion_input(other, tmp_path / "coco_other"))
    with pytest.raises(models.PromptableMaskModelError, match="which is no merged_training_zarr input"):
        _register(world)
    assert mfx.counts(world["registry"]) == (0, 0, 0)


@pytest.mark.parametrize("data_dir", ["../good", "x"])
def test_a_conversion_manifest_cannot_point_its_digest_elsewhere(tmp_path, stores, merged, data_dir) -> None:
    import shutil

    from fisheye.training import subject_mask_training_zarr_to_coco as coco

    world = rx.registry_world(tmp_path, stores, merged, convert=True)
    conversion = tmp_path / "coco_conversion"
    shutil.copytree(conversion / "coco", tmp_path / "good")
    (conversion / "x").mkdir()
    manifest = json.loads((conversion / "conversion_manifest.json").read_text())
    manifest["output"]["data_dir"] = data_dir
    (conversion / "conversion_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(coco.CocoConversionError, match="names data folder"):
        coco.verify_subject_mask_coco_conversion(conversion)
    world["document"]["inputs"][-1]["recorded_digest"] = rx.tree_digest(conversion)
    _register(world)
    with pytest.raises(models.PromptableMaskModelError, match="training_data_export/coco_conversion is not a registered"):
        _promote(world)


def test_a_training_data_export_that_is_not_a_conversion_still_blocks(tmp_path, stores, merged) -> None:
    world = rx.registry_world(tmp_path, stores, merged)
    scratch = tmp_path / "scratch_coco"
    scratch.mkdir()
    (scratch / "_annotations.coco.json").write_text("{}")
    world["document"]["inputs"].append({"role": inputs.ROLE_TRAINING_DATA_EXPORT, "input_key": "scratch",
                                        "presence": "present", "current_path": str(scratch)})
    _register(world)
    with pytest.raises(models.PromptableMaskModelError, match="training_data_export/scratch is not a registered"):
        _promote(world)


def test_a_split_by_recording_needs_a_test_recording(tmp_path, stores) -> None:
    with pytest.raises(ValueError, match="at least one test recording"):
        rx.export(stores, tmp_path / "o.zarr", test_recordings=[])


def test_an_export_holding_a_symlinked_folder_is_refused_at_registration(tmp_path, stores, merged) -> None:
    import shutil

    world = rx.registry_world(tmp_path, stores, merged, convert=False)
    chunks = merged / "subject_mask_runs" / rx.EXPORT_RUN / "masks_roi" / "c"
    moved = tmp_path / "masks_elsewhere"
    shutil.move(str(chunks), str(moved))
    chunks.symlink_to(moved, target_is_directory=True)
    with pytest.raises(models.PromptableMaskModelError, match="cannot contain symlinks"):
        _register(world)
    assert mfx.counts(world["registry"]) == (0, 0, 0)


def test_the_reviewers_window_approval_withdrawn_at_the_first_digest_is_refused(tmp_path, stores, monkeypatch) -> None:
    """The reviewer's repro: approval withdrawn as the first digest is taken. It used to export and promote."""

    real = export_mod._source_selections
    calls = []

    def unapprove_at_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            group = _rw(stores["recA"])[f"refined_subject_masks_runs/{rx.REFINED_RUN}"]
            reviews = dict(group.attrs["component_review_statuses"])
            reviews["eye_left"] = {**reviews["eye_left"], "state": "needs_review"}
            group.attrs["component_review_statuses"] = reviews
        return real(*args, **kwargs)

    monkeypatch.setattr(export_mod, "_source_selections", unapprove_at_first)
    with pytest.raises(ValueError, match="'eye_left' is not approved"):
        rx.export(stores, tmp_path / "o.zarr")


# --- review of PR #653, second round ----------------------------------------------------


def test_stores_shaped_like_the_real_ones_export_register_verified_and_are_refused_only_by_the_conversion_rule(
        tmp_path) -> None:
    """Must-fix 1: no dataset_id attribute; the registry's ids are '<session_uuid>:z<hash>'."""

    world = rx.registry_shaped_world(tmp_path, convert=True)
    ids = models.merged_export_lineage(world["merged"])["source_dataset_ids"]
    assert ids == [world["dataset_ids"][rec] for rec in rx.RECORDINGS]
    assert all(":z" in dataset_id for dataset_id in ids)
    assert _register(world)["status"] == "awaiting_promotion"
    _assert_every_check_verified(world)
    merged_id = world["document"]["inputs"][1]["input_key"]
    assert _not_promotable_because(world) == [
        f"training_data_export/coco_conversion is the COCO conversion of merged export {merged_id!r}: a model "
        "trained through the conversion cannot be promoted yet (its content is not compared with the export)"]
    with pytest.raises(models.PromptableMaskModelError, match="cannot be promoted yet"):
        _promote(world)


def test_stored_splits_that_differ_from_the_receipt_are_not_promotable(tmp_path, stores, merged) -> None:
    """Should-fix 3: recB's rows rewritten across train and test; receipt and strategy still say train."""

    splits = _rw(merged)["splits"]
    splits.create_array("train_indices", data=np.arange(8), overwrite=True)
    splits.create_array("test_indices", data=np.arange(8, 15), overwrite=True)
    lineage = models.merged_export_lineage(merged)
    assert lineage["splits_partition_rows"] is True
    assert lineage["splits_match_records"] is False and lineage["splits_match_strategy"] is False
    world = rx.registry_world(tmp_path, stores, merged)
    document = mfx.manifest_copy(world, held_out_recordings=["recZ"])
    document["inputs"] = world["document"]["inputs"]
    _register(world, document)
    problems = _problems(world)
    assert any("differ from the splits its per-source digests cover" in item for item in problems)
    assert any("not what its split by recording gives" in item for item in problems)
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_a_held_out_name_is_looked_up_across_the_whole_registry(tmp_path, stores, merged) -> None:
    """Should-fix 4: recD_v2 is registered outside the set and shares recB's recording_id."""

    import shutil

    copy = tmp_path / "recordings" / "recD_v2" / "zarr" / "x_training.zarr"
    copy.parent.mkdir(parents=True)
    shutil.copytree(stores["recB"], copy)
    world = rx.registry_world(tmp_path, stores, merged)
    mfx.insert_dataset(world["registry"], "ds_other", copy, kind="source_recording", use="training")
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE datasets SET recording_id = 'uid-B' WHERE dataset_id IN ('ds_recB', 'ds_other')")
    conn.commit()
    conn.close()
    world["document"]["held_out_recordings"] = ["recD_v2"]
    with pytest.raises(models.PromptableMaskModelError, match="uid-B .dataset ds_recB."):
        _register(world)


def test_source_roi_idx_is_compared(tmp_path, stores, merged) -> None:
    _rw(merged)["source_index/source_roi_idx"][:] = 0
    world = rx.registry_world(tmp_path, stores, merged)
    _register(world)
    assert any("source_roi_idx is not 0..N-1" in item for item in _problems(world))
    with pytest.raises(models.PromptableMaskModelError, match="not verified at registration"):
        _promote(world)


def test_the_validator_refuses_a_corrupt_mask_chunk(tmp_path, stores, merged) -> None:
    """Should-fix 5: the validator decodes every image and mask chunk again, in row blocks."""

    chunk = next(path for path in sorted((merged / "subject_mask_runs" / rx.EXPORT_RUN / "masks_roi" / "c").rglob("*"))
                 if path.is_file())
    chunk.write_bytes(b"\x00\x01garbage")
    with pytest.raises(ValueError, match="masks_roi rows 0.. cannot be read"):
        export_mod.validate_merged_subject_mask_training_zarr(merged)


# --- the registered id under --record-source-selection (real-data dry run, RedScare) ----


def _registry_with(tmp_path: Path, stores: dict[str, Path]) -> Path:
    from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template

    path = tmp_path / "registry.sqlite"
    registry_from_empty_template(path).close()
    for rec, store in stores.items():
        mfx.insert_dataset(path, f"registered_{rec}", store, kind="source_recording", use="training")
    return path


def test_a_recorded_selection_without_a_registry_refuses_a_store_with_no_dataset_id(tmp_path, stores) -> None:
    """Without --registry the bare session id would be recorded, which is not the registered id."""

    group = _rw(stores["recB"])
    del group.attrs["dataset_id"]
    out = tmp_path / "datasets" / "set_merged.zarr"
    with pytest.raises(ValueError, match="needs --registry for a store with no dataset_id"):
        rx.export(stores, out)
    assert not out.exists()
    rx.export(stores, out, registry=_registry_with(tmp_path, stores))
    assert [entry["dataset_id"] for entry in _open(out).attrs["training_export"][EXPORT_SOURCE_DIGESTS_KEY]] == [
        "registered_recA", "registered_recB", "registered_recC"]


def test_a_registered_store_that_scan_zarr_refuses_exports_with_its_registered_id(tmp_path, stores) -> None:
    """Like the RedScare store: NaN in its root metadata, so Registry.scan_zarr refuses it."""

    from fisheye.registry.db import Registry

    for store in stores.values():
        group = _rw(store)
        del group.attrs["dataset_id"]
        group.attrs["metrics_summary"] = {"centroid_error_mean": float("nan")}
    registry_path = _registry_with(tmp_path, stores)
    probe = Registry(tmp_path / "probe.sqlite")
    try:
        with pytest.raises(Exception, match="strict JSON|NaN"):
            probe.scan_zarr(stores["recA"])
    finally:
        probe.close()
    out = tmp_path / "datasets" / "set_merged.zarr"
    rx.export(stores, out, registry=registry_path)
    export = _open(out).attrs["training_export"]
    assert [entry["dataset_id"] for entry in export[EXPORT_SOURCE_DIGESTS_KEY]] == [
        "registered_recA", "registered_recB", "registered_recC"]
    assert models.merged_export_lineage(out)["source_dataset_ids"] == [
        "registered_recA", "registered_recB", "registered_recC"]
    assert export["registry_registration"]["source_dataset_ids"] == [
        "registered_recA", "registered_recB", "registered_recC"]


def test_an_unregistered_store_is_refused_under_the_option(tmp_path, stores) -> None:
    registry_path = _registry_with(tmp_path, {rec: path for rec, path in stores.items() if rec != "recB"})
    out = tmp_path / "datasets" / "set_merged.zarr"
    with pytest.raises(ValueError, match="registered per-recording stores only: .*registered as 0 datasets"):
        rx.export(stores, out, registry=registry_path)
    assert not out.exists() or not (out / SELECTION_RECEIPT_FILENAME).exists()


def test_a_store_registered_as_another_kind_is_refused_under_the_option(tmp_path, stores) -> None:
    registry_path = _registry_with(tmp_path, stores)
    conn = sqlite3.connect(str(registry_path))
    conn.execute("UPDATE datasets SET artifact_kind = 'derived_analysis' WHERE dataset_id = 'registered_recB'")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="'registered_recB' is not a registered per-recording training store"):
        rx.export(stores, tmp_path / "o.zarr", registry=registry_path)
