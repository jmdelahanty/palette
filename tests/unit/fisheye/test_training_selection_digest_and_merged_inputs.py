"""The training-selection digest, and a merged export as a promptable model's trained input.

``palette.training_selection_sha256.v2`` covers what an export read from one
per-recording store. A merged export (``merged_training_zarr``) is promotable
only when its own record names registered per-recording sources with such a
digest each, written by ``export_subject_mask_training_zarr`` with
``record_source_selection`` (see also test_promptable_retrain_export.py).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.registry import promptable_mask_models as models
from fisheye.registry import training_run_inputs as inputs
from fisheye.registry.db import Registry
from fisheye.shared.training_selection_digest import (
    TRAINING_SELECTION_DIGEST_SCHEMA_ID,
    TrainingSelectionDigestError,
    build_selection_receipt,
    training_selection_digest,
)
from fisheye.shared.zarr.benchmark_fixture import inventory_tree
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye.test_export_subject_mask_seed_validity import (
    _approve_all,
    _editable,
    _export,
    _seeded_store,
)

RUN = "refined_seed_001"


@pytest.fixture
def store(tmp_path: Path) -> Path:
    path = _seeded_store(tmp_path)
    _editable(path)
    return path


def _digest(store: Path, rows=(0, 1, 2), dataset_id="rec_seed", target="subject_v1_lr", splits=None) -> dict:
    run = {"refined_run": RUN, "rows": list(rows), **({"splits": splits} if splits is not None else {})}
    return training_selection_digest(store, dataset_id=dataset_id, runs=[run], target_label_schema_id=target)


# --- the digest ---------------------------------------------------------------


def test_the_digest_covers_the_selection_and_not_the_path(store, tmp_path) -> None:
    first = _digest(store)
    assert first["digest_schema_id"] == TRAINING_SELECTION_DIGEST_SCHEMA_ID
    assert len(first["tree_sha256"]) == 64
    # available_channels, masks_roi, frame_indices, source_crop_row_ids, edit_applied, seed_valid, roi_images
    assert first["file_count"] == 7 and first["byte_count"] > 0
    assert first["coverage"]["runs"][0]["rows"] == [0, 1, 2]
    assert first["coverage"]["runs"][0]["source_crop_run"] == "crop_001"
    copy = tmp_path / "elsewhere" / "copy.zarr"
    shutil.copytree(store, copy)
    assert _digest(copy)["tree_sha256"] == first["tree_sha256"]
    assert _digest(store, rows=(2, 0, 1))["tree_sha256"] == first["tree_sha256"]  # order-free selection
    assert _digest(store, rows=(0, 1))["tree_sha256"] != first["tree_sha256"]
    assert _digest(store, dataset_id="other")["tree_sha256"] != first["tree_sha256"]


def test_the_digest_changes_with_the_selected_pixels_only(store) -> None:
    before = _digest(store, rows=(0, 1))
    group = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    masks = group[f"refined_subject_masks_runs/{RUN}/masks_roi"]
    edited = np.asarray(masks[3]).copy()
    edited[0] = 1 - edited[0]
    masks[3] = edited  # row 3 is not selected
    assert _digest(store, rows=(0, 1))["tree_sha256"] == before["tree_sha256"]
    edited = np.asarray(masks[1]).copy()
    edited[0] = 1 - edited[0]
    masks[1] = edited
    assert _digest(store, rows=(0, 1))["tree_sha256"] != before["tree_sha256"]
    images = group["crop_runs/crop_001/roi_images"]
    after_mask = _digest(store, rows=(0, 1))["tree_sha256"]
    images[0] = 255 - np.asarray(images[0])
    assert _digest(store, rows=(0, 1))["tree_sha256"] != after_mask


@pytest.mark.parametrize(
    ("runs", "message"),
    [
        ([], "at least one"),
        ([{"refined_run": RUN, "rows": []}], "empty"),
        ([{"refined_run": RUN, "rows": [0, 0]}], "repeats"),
        ([{"refined_run": RUN, "rows": [99]}], "must lie in"),
        ([{"refined_run": "nope", "rows": [0]}], "absent"),
        ([{"refined_run": RUN, "rows": [0]}, {"refined_run": RUN, "rows": [1]}], "named twice"),
    ],
)
def test_the_digest_refuses_a_bad_selection(store, runs, message) -> None:
    with pytest.raises(TrainingSelectionDigestError, match=message):
        training_selection_digest(store, dataset_id="rec_seed", runs=runs, target_label_schema_id="subject_v1_lr")


def test_v2_digests_what_decides_supervision(store) -> None:
    """Review finding S5: each of these changes supervision, so each changes the digest."""

    before = _digest(store)["tree_sha256"]
    assert _digest(store, target="subject_v1_union")["tree_sha256"] != before
    assert _digest(store, splits={"train": [0, 1], "val": [2]})["tree_sha256"] != before
    assert (_digest(store, splits={"train": [0, 1], "val": [2]})["tree_sha256"]
            != _digest(store, splits={"train": [0], "val": [1, 2]})["tree_sha256"])
    group = zarr.open_group(str(store), mode="r+", use_consolidated=False)[f"refined_subject_masks_runs/{RUN}"]
    channels = group["available_channels"]
    channels[1] = False
    assert _digest(store)["tree_sha256"] != before
    channels[1] = True
    assert _digest(store)["tree_sha256"] == before
    reviews = dict(group.attrs["component_review_statuses"])
    reviews["eye_left"] = {**reviews["eye_left"], "state": "approved"}
    group.attrs["component_review_statuses"] = reviews
    assert _digest(store)["tree_sha256"] != before
    assert _digest(store)["coverage"]["runs"][0]["review_states"]["eye_left"] == "approved"


@pytest.mark.parametrize(
    ("splits", "message"),
    [({"train": [0, 1]}, "do not cover"), ({"train": [0, 1, 2], "val": [2]}, "two splits"),
     ({"train": [0, 1, 2, 3]}, "outside the selection")],
)
def test_v2_splits_must_partition_the_selection(store, splits, message) -> None:
    with pytest.raises(TrainingSelectionDigestError, match=message):
        _digest(store, splits=splits)


def test_no_producer_outside_tests_writes_the_v1_schemas() -> None:
    src = Path(__file__).resolve().parents[3] / "src"
    hits = [str(path) for path in src.rglob("*.py")
            if "training_selection_sha256.v1" in path.read_text(encoding="utf-8")
            or "training_export_selection_receipt.v1" in path.read_text(encoding="utf-8")]
    assert hits == []
    assert TRAINING_SELECTION_DIGEST_SCHEMA_ID == "palette.training_selection_sha256.v2"


# --- a merged export as the trained input ------------------------------------------


@pytest.fixture
def merged_world(tmp_path: Path, store: Path) -> dict:
    _approve_all(store)
    merged = tmp_path / "datasets" / "set" / "set_merged.zarr"
    _export(store, merged, source_stage_group="refined_subject_masks_runs", subject_run=RUN,
            subject_label_schema="subject_v1_lr")
    world = mfx.make_world(tmp_path / "w")
    mfx.insert_dataset(world["registry"], "rec_seed", store, kind="source_recording", use="training")
    mfx.insert_dataset(world["registry"], "set_merged", merged, kind="derived_training_merge", use="training")
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE training_sets SET dataset_ids_json = ? WHERE set_id = ?",
                 ('["rec_seed", "set_merged"]', mfx.SET_ID))
    conn.commit()
    conn.close()
    document = mfx.manifest_copy(world)
    document["inputs"] = [document["inputs"][0], {
        "role": inputs.ROLE_MERGED_TRAINING_ZARR, "input_key": "set_merged", "presence": "present",
        "current_path": str(merged),
        "recorded_digest": {"digest_schema_id": "palette.tree_sha256.path_size_content.v1",
                            "tree_sha256": "7" * 64, "file_count": 10, "byte_count": 1000}}]
    world.update(merged=merged, store_seed=store, document=document)
    return world


def _tree_digest(path: Path) -> dict:
    inventory = inventory_tree(path)
    return {"digest_schema_id": "palette.tree_sha256.path_size_content.v1", "tree_sha256": inventory.tree_sha256,
            "file_count": inventory.file_count, "byte_count": inventory.apparent_bytes}


def _register(world: dict, document: dict, *, digest_now: bool = True) -> dict:
    merged = [item for item in document["inputs"] if item["role"] == inputs.ROLE_MERGED_TRAINING_ZARR]
    if digest_now and merged and "recorded_digest" in merged[0]:
        merged[0]["recorded_digest"] = _tree_digest(world["merged"])  # as the export recorded it
    registry = Registry(world["registry"])
    try:
        return models.plan_and_register_promptable_mask_model(registry.conn, document)
    finally:
        registry.close()


def _promote(world: dict) -> dict:
    conn = sqlite3.connect(str(world["registry"]))
    try:
        return models.promote_promptable_mask_model(conn, mfx.RUN_ID)
    finally:
        conn.close()


def _register_and_promote(world: dict, document: dict, **options) -> dict:
    """Registration creates awaiting_promotion; promotion is the separate step that checks promotability."""

    assert _register(world, document, **options)["status"] == "awaiting_promotion"
    return _promote(world)


def test_the_export_records_its_sources_but_no_per_source_digest_so_promotion_is_refused(merged_world) -> None:
    lineage = models.merged_export_lineage(merged_world["merged"])
    assert lineage["source_dataset_ids"] == ["rec_seed"]
    assert lineage["source_subject_mask_runs"] == [RUN]
    assert lineage[models.MERGED_SOURCE_DIGESTS_KEY] is None
    _register(merged_world, merged_world["document"])
    with pytest.raises(models.PromptableMaskModelError,
                       match="records no per-source training-time digests .training_export.source_training_selection_digests"):
        _promote(merged_world)
    conn = sqlite3.connect(str(merged_world["registry"]))
    try:
        row = conn.execute(f"SELECT role, digest_schema_id, evidence_json FROM {inputs.TABLE} "
                           "WHERE run_id = ? AND role = 'merged_training_zarr'", (mfx.RUN_ID,)).fetchone()
        assert row[1] == "palette.tree_sha256.path_size_content.v1"
        assert '"lineage"' in row[2] and '"rec_seed"' in row[2]
        with pytest.raises(models.PromptableMaskModelError, match="per-source training-time digests"):
            models.promote_promptable_mask_model(conn, mfx.RUN_ID)
    finally:
        conn.close()


def _export_with_records(world: dict) -> None:
    """Export the store again, this time recording its selection digest and receipt."""

    shutil.rmtree(world["merged"])
    _export(world["store_seed"], world["merged"], source_stage_group="refined_subject_masks_runs",
            subject_run=RUN, subject_label_schema="subject_v1_lr", record_source_selection=True)


def test_a_merged_export_with_per_source_digests_is_refused_only_by_the_conversion_rule(merged_world) -> None:
    """Every check of the merged export verifies; only the missing COCO conversion declaration remains."""

    _export_with_records(merged_world)
    _register(merged_world, merged_world["document"])
    conn = sqlite3.connect(str(merged_world["registry"]))
    try:
        evidence = json.loads(conn.execute(f"SELECT evidence_json FROM {inputs.TABLE} "
                                           "WHERE role = 'merged_training_zarr'").fetchone()[0])
    finally:
        conn.close()
    assert evidence[models.SOURCE_SELECTION_CHECK_KEY]["verified"] is True
    with pytest.raises(models.PromptableMaskModelError) as refused:
        _promote(merged_world)
    assert str(refused.value) == (
        f"model {mfx.RUN_ID!r} cannot be promoted: merged export 'set_merged': no declared, verified COCO "
        "conversion (training_data_export input) names it by tree digest; a model trained through the "
        "conversion must record it")


def test_per_source_digests_written_by_hand_into_an_export_are_not_promotable(merged_world) -> None:
    """Enforcement correction (2026-12-23): records must match the export's own receipt and rows."""

    root = zarr.open_group(str(merged_world["merged"]), mode="r+", use_consolidated=False)
    export = dict(root.attrs["training_export"])
    record = _digest(merged_world["store_seed"], rows=range(5))
    export[models.MERGED_SOURCE_DIGESTS_KEY] = [{"dataset_id": "rec_seed", **{
        key: record[key] for key in ("digest_schema_id", "tree_sha256", "file_count", "byte_count")}}]
    root.attrs["training_export"] = export
    with pytest.raises(models.PromptableMaskModelError, match="per-source digests were not verified"):
        _register_and_promote(merged_world, merged_world["document"])


def _row(registry_path: Path, table: str) -> dict:
    conn = sqlite3.connect(str(registry_path))
    conn.row_factory = sqlite3.Row
    try:
        return dict(conn.execute(f"SELECT * FROM {table} WHERE run_id = ?", (mfx.RUN_ID,)).fetchone())
    finally:
        conn.close()


def test_promotion_changes_only_the_status_and_lookups_follow_it(merged_world, monkeypatch) -> None:
    """The promotion mechanics, with promotability forced: no real model is promotable in this version."""

    _export_with_records(merged_world)
    _register(merged_world, merged_world["document"])
    monkeypatch.setattr(models, "_promotability", lambda conn, rows: (True, []))
    before = (_row(merged_world["registry"], "training_runs"), _row(merged_world["registry"], "training_models"))
    conn = sqlite3.connect(str(merged_world["registry"]))
    try:
        with pytest.raises(models.PromptableMaskModelError, match="unattended use takes only 'success'"):
            models.resolve_unattended_promptable_mask_model(conn, mfx.RUN_ID)
        result = models.promote_promptable_mask_model(conn, mfx.RUN_ID)
        assert result["status"] == "success" and result["re_verified"]
        assert any("nothing is re-hashed" in item for item in result["not_re_verified"])
        assert models.resolve_unattended_promptable_mask_model(conn, mfx.RUN_ID).status == "success"
        with pytest.raises(models.PromptableMaskModelError, match="only 'awaiting_promotion'"):
            models.promote_promptable_mask_model(conn, mfx.RUN_ID)
    finally:
        conn.close()
    after = (_row(merged_world["registry"], "training_runs"), _row(merged_world["registry"], "training_models"))
    for old, new in zip(before, after):
        assert old["status"] == "awaiting_promotion" and new["status"] == "success"
        assert {k: v for k, v in old.items() if k != "status"} == {k: v for k, v in new.items() if k != "status"}


def test_a_merged_export_whose_source_is_not_a_registered_store_is_not_promotable(merged_world) -> None:
    conn = sqlite3.connect(str(merged_world["registry"]))
    conn.execute("UPDATE datasets SET artifact_kind = 'derived_analysis' WHERE dataset_id = 'rec_seed'")
    conn.commit()
    conn.close()
    with pytest.raises(models.PromptableMaskModelError, match="source 'rec_seed' is not a registered"):
        _register_and_promote(merged_world, merged_world["document"])


def test_the_set_must_name_the_merged_export_and_its_sources(merged_world) -> None:
    conn = sqlite3.connect(str(merged_world["registry"]))
    conn.execute("UPDATE training_sets SET dataset_ids_json = '[\"set_merged\"]' WHERE set_id = ?", (mfx.SET_ID,))
    conn.commit()
    conn.close()
    with pytest.raises(models.PromptableMaskModelError, match="with the merged exports' sources"):
        _register(merged_world, merged_world["document"])


def test_a_merged_input_needs_an_export_time_tree_digest_or_an_explicit_none(merged_world) -> None:
    document = merged_world["document"]
    document["inputs"][1]["recorded_digest"]["digest_schema_id"] = TRAINING_SELECTION_DIGEST_SCHEMA_ID
    with pytest.raises(models.PromptableMaskModelError, match="must be 'palette.tree_sha256"):
        _register(merged_world, document, digest_now=False)
    document["inputs"][1].pop("recorded_digest")
    document["inputs"][1]["training_time_digest"] = "not_recorded"
    _register(merged_world, document)


def test_a_merged_export_that_differs_from_its_recorded_digest_is_refused(merged_world) -> None:
    document = merged_world["document"]
    document["inputs"][1]["recorded_digest"] = _tree_digest(merged_world["merged"])
    root = zarr.open_group(str(merged_world["merged"]), mode="r+", use_consolidated=False)
    root.attrs["note"] = "changed after export"
    with pytest.raises(models.PromptableMaskModelError, match="has digest"):
        _register(merged_world, document, digest_now=False)
    assert mfx.counts(merged_world["registry"]) == (0, 0, 0)


def test_lineage_and_per_source_digests_come_from_the_export_never_the_manifest(merged_world) -> None:
    document = merged_world["document"]
    claimed = [{"dataset_id": "rec_seed", "digest_schema_id": TRAINING_SELECTION_DIGEST_SCHEMA_ID,
                "tree_sha256": "1" * 64, "file_count": 1, "byte_count": 1}]
    document["inputs"][1]["evidence"] = {
        models.MERGED_SOURCE_DIGESTS_KEY: claimed, "lineage": {"source_dataset_ids": ["rec_seed"],
                                                             models.MERGED_SOURCE_DIGESTS_KEY: claimed}}
    with pytest.raises(models.PromptableMaskModelError, match="per-source training-time digests"):
        _register_and_promote(merged_world, document)
    conn = sqlite3.connect(str(merged_world["registry"]))
    evidence = json.loads(conn.execute(
        f"SELECT evidence_json FROM {inputs.TABLE} WHERE role = 'merged_training_zarr'").fetchone()[0])
    conn.close()
    assert evidence["lineage"][models.MERGED_SOURCE_DIGESTS_KEY] is None  # read from the export
    assert evidence["declared"][models.MERGED_SOURCE_DIGESTS_KEY] == claimed  # kept only as declared
    assert evidence["content_verified_at_registration"] is True


def _real_store_world(tmp_path: Path, store: Path) -> dict:
    world = mfx.make_world(tmp_path / "w")
    mfx.insert_dataset(world["registry"], "rec_seed", store, kind="source_recording", use="training")
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE training_sets SET dataset_ids_json = '[\"rec_seed\"]' WHERE set_id = ?", (mfx.SET_ID,))
    conn.commit()
    conn.close()
    digest = _digest(store)
    receipt_path = tmp_path / "export_receipt.json"
    receipt = build_selection_receipt([{"dataset_id": "rec_seed", "store_path": str(store), **digest}],
                                      export_tool="test", created_at_utc="2026-12-22T00:00:00Z")
    receipt_path.write_text(json.dumps(receipt))
    document = mfx.manifest_copy(world)
    document["inputs"] = [document["inputs"][0], {
        "role": inputs.ROLE_TRAINING_STORE, "input_key": "rec_seed", "presence": "present",
        "current_path": str(store),
        "recorded_digest": {key: digest[key] for key in ("digest_schema_id", "tree_sha256", "file_count", "byte_count")},
        "coverage": {"dataset_id": "rec_seed", "runs": [{"refined_run": RUN, "rows": [0, 1, 2]}]},
        "evidence": {"export_receipt": {"path": str(receipt_path), "sha256": mfx.sha(receipt_path)}}}]
    world["document"] = document
    return world


def _store_evidence(world: dict) -> dict:
    conn = sqlite3.connect(str(world["registry"]))
    try:
        return json.loads(conn.execute(
            f"SELECT evidence_json FROM {inputs.TABLE} WHERE input_key = 'rec_seed'").fetchone()[0])
    finally:
        conn.close()


def test_a_real_receipt_registers_and_the_store_is_unchanged_since_export(tmp_path, store) -> None:
    world = _real_store_world(tmp_path, store)
    assert _register(world, world["document"])["status"] == "awaiting_promotion"
    evidence = _store_evidence(world)
    assert evidence["export_receipt_verified"] is True
    assert evidence["selection_unchanged_since_export"] is True
    # A receipt the operator named is evidence, not proof the export wrote it.
    with pytest.raises(models.PromptableMaskModelError, match="operator-named receipt"):
        _promote(world)


def test_a_store_edited_since_export_still_registers_with_its_export_digest(tmp_path, store) -> None:
    world = _real_store_world(tmp_path, store)
    masks = zarr.open_group(str(store), mode="r+", use_consolidated=False)[f"refined_subject_masks_runs/{RUN}/masks_roi"]
    edited = np.asarray(masks[0]).copy()
    edited[0] = 1 - edited[0]
    masks[0] = edited
    _register(world, world["document"])
    evidence = _store_evidence(world)
    assert evidence["selection_unchanged_since_export"] is False
    assert evidence["selection_digest_now"] != world["document"]["inputs"][1]["recorded_digest"]["tree_sha256"]


def test_the_receipt_schema_refuses_malformed_receipts(store) -> None:
    from fisheye.shared.training_selection_digest import validate_selection_receipt

    selection = {"dataset_id": "rec_seed", "store_path": str(store), **_digest(store)}
    receipt = build_selection_receipt([selection], export_tool="t", created_at_utc="now")
    assert validate_selection_receipt(receipt)["selections"][0]["dataset_id"] == "rec_seed"
    for broken, message in (
        ({**receipt, "schema": "x"}, "schema"),
        ({**receipt, "extra": 1}, "unexpected"),
        ({**receipt, "selections": []}, "no selections"),
        ({**receipt, "selections": [selection, selection]}, "twice"),
        ({**receipt, "selections": [{**selection, "digest_schema_id": "palette.tree_sha256.path_size_content.v1"}]},
         "training-selection"),
        ({**receipt, "selections": [{**selection, "dataset_id": "other"}]}, "another dataset"),
    ):
        with pytest.raises(TrainingSelectionDigestError, match=message):
            validate_selection_receipt(broken)
