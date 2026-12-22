"""The training-selection digest, and a merged export as a promptable model's trained input.

``palette.training_selection_sha256.v1`` covers what an export read from one
per-recording store. A merged export (``merged_training_zarr``) is promotable
only when its own record names registered per-recording sources with such a
digest each; ``export_subject_mask_training_zarr`` does not record them today.
"""

from __future__ import annotations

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
    training_selection_digest,
)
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


def _digest(store: Path, rows=(0, 1, 2), dataset_id="rec_seed") -> dict:
    return training_selection_digest(store, dataset_id=dataset_id, runs=[{"refined_run": RUN, "rows": list(rows)}])


# --- the digest ---------------------------------------------------------------


def test_the_digest_covers_the_selection_and_not_the_path(store, tmp_path) -> None:
    first = _digest(store)
    assert first["digest_schema_id"] == TRAINING_SELECTION_DIGEST_SCHEMA_ID
    assert len(first["tree_sha256"]) == 64
    # masks_roi, frame_indices, source_crop_row_ids, edit_applied, seed_valid, roi_images
    assert first["file_count"] == 6 and first["byte_count"] > 0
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
        training_selection_digest(store, dataset_id="rec_seed", runs=runs)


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


def _register(world: dict, document: dict) -> dict:
    registry = Registry(world["registry"])
    try:
        return models.plan_and_register_promptable_mask_model(registry.conn, document)
    finally:
        registry.close()


def test_the_export_records_its_sources_but_no_per_source_digest_so_promotion_is_refused(merged_world) -> None:
    lineage = models.merged_export_lineage(merged_world["merged"])
    assert lineage["source_dataset_ids"] == ["rec_seed"]
    assert lineage["source_subject_mask_runs"] == [RUN]
    assert lineage[models.MERGED_SOURCE_DIGESTS_KEY] is None
    document = dict(merged_world["document"], status="success")
    with pytest.raises(models.PromptableMaskModelError,
                       match="records no per-source training-time digests .training_export.source_training_selection_digests"):
        _register(merged_world, document)
    _register(merged_world, merged_world["document"])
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


def test_a_merged_export_with_per_source_digests_of_registered_stores_is_promotable(merged_world) -> None:
    root = zarr.open_group(str(merged_world["merged"]), mode="r+", use_consolidated=False)
    export = dict(root.attrs["training_export"])
    record = _digest(merged_world["store_seed"], rows=range(5))
    export[models.MERGED_SOURCE_DIGESTS_KEY] = [{"dataset_id": "rec_seed", **{
        key: record[key] for key in ("digest_schema_id", "tree_sha256", "file_count", "byte_count")}}]
    root.attrs["training_export"] = export
    assert _register(merged_world, dict(merged_world["document"], status="success"))["status"] == "success"


def test_a_merged_export_whose_source_is_not_a_registered_store_is_not_promotable(merged_world) -> None:
    conn = sqlite3.connect(str(merged_world["registry"]))
    conn.execute("UPDATE datasets SET artifact_kind = 'derived_analysis' WHERE dataset_id = 'rec_seed'")
    conn.commit()
    conn.close()
    with pytest.raises(models.PromptableMaskModelError, match="source 'rec_seed' is not a registered"):
        _register(merged_world, dict(merged_world["document"], status="success"))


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
        _register(merged_world, document)
    document["inputs"][1].pop("recorded_digest")
    document["inputs"][1]["training_time_digest"] = "not_recorded"
    _register(merged_world, document)
