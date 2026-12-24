"""Reviewed per-recording stores from real writers, a real export of them, and a temporary registry.

Each store is ``<tmp>/recordings/<rec>/zarr/<rec>_training.zarr``: a crop run,
a promptable seed run written by ``seed_subject_masks_promptable`` from the
fake predictor's plan, an editable run made by ``prepare_refined_subject_run``,
an optional swim bladder drawn and applied on row 2 (whose seed is empty) by
``write_refined_subject_mask_edit``, and every component approved through
``apply_component_review_status``. Row 2's eyes are an empty, unedited seed
(one eye detected), so the export marks them unsupervised.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from fisheye.registry import training_run_inputs as inputs
from fisheye.segmentation import seed_subject_masks_promptable as seed_mod
from fisheye.shared.zarr.benchmark_fixture import inventory_tree
from fisheye.tune import refined_subject_mask_review as review
from fisheye.utils.export_subject_mask_training_zarr import (
    SubjectMergeSourceSpec,
    export_merged_subject_mask_training_zarr_from_sources,
)
from tests.unit.fisheye import _promptable_model_fixtures as mfx
from tests.unit.fisheye import _promptable_seed_fixtures as fx
from tests.unit.fisheye.test_export_subject_mask_seed_validity import _approve_all, _editable

REFINED_RUN = "refined_seed_001"
EXPORT_RUN = "export_run"
LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
RECORDINGS = ("recA", "recB", "recC")


def store_path(root: Path, recording: str) -> Path:
    return root / "recordings" / recording / "zarr" / f"{recording}_training.zarr"


def reviewed_store(root: Path, recording: str, *, seed: int = 0, draw_bladder_row2: bool = True) -> Path:
    store = fx.make_store(store_path(root, recording), seed=seed)
    group = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    group.attrs.update({"dataset_id": f"ds_{recording}", "session_uuid": f"ds_{recording}"})
    group["crop_runs"][fx.CROP_RUN].create_array("bbox_norm_coords", data=np.zeros((5, 4), dtype=np.float32))
    intermediate = root / f"{recording}_seed.npz"
    fx.write_intermediate(store, intermediate)
    seed_mod.seed_subject_masks_promptable(store, **fx.seed_kwargs(store, intermediate))
    _editable(store)
    if draw_bladder_row2:
        summary = review.write_refined_subject_mask_edit(
            store, refined_run=REFINED_RUN, component_name="swim_bladder", roi_index=2,
            mask=fx.disk(fx.BLADDER_XY, 4).astype(np.uint8), expected_row_revision=0,
        )
        assert summary["ok"] is True
    _approve_all(store)
    return store


def reviewed_stores(root: Path) -> dict[str, Path]:
    return {rec: reviewed_store(root, rec, seed=index) for index, rec in enumerate(RECORDINGS)}


def export(stores: dict[str, Path], out: Path, **options: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(
        subject_label_schema="subject_v1_lr", run_name=EXPORT_RUN,
        split_strategy="by_recording", test_recordings=["recC"], record_source_selection=True,
    )
    kwargs.update(options)
    return export_merged_subject_mask_training_zarr_from_sources(
        source_specs=[SubjectMergeSourceSpec(path, subject_run=REFINED_RUN, stage_group="refined_subject_masks_runs")
                      for path in stores.values()],
        out_zarr=out, **kwargs,
    )


def tree_digest(path: Path) -> dict[str, Any]:
    inventory = inventory_tree(path)
    return {"digest_schema_id": "palette.tree_sha256.path_size_content.v1", "tree_sha256": inventory.tree_sha256,
            "file_count": inventory.file_count, "byte_count": inventory.apparent_bytes}


def conversion_input(merged: Path, out_dir: Path, *, input_key: str = "coco_conversion") -> dict[str, Any]:
    """Convert ``merged`` to COCO at ``out_dir`` and declare it as the model's ``training_data_export`` input."""

    from fisheye.training.subject_mask_training_zarr_to_coco import convert_subject_mask_training_zarr_to_coco

    convert_subject_mask_training_zarr_to_coco(
        merged, expected_tree_sha256=tree_digest(merged)["tree_sha256"], out_dir=out_dir)
    return {"role": inputs.ROLE_TRAINING_DATA_EXPORT, "input_key": input_key, "presence": "present",
            "current_path": str(out_dir), "recorded_digest": tree_digest(out_dir)}


def registry_world(root: Path, stores: dict[str, Path], merged: Path, *, convert: bool = False) -> dict[str, Any]:
    """A temporary registry naming the stores and the export, and a manifest with the export as input.

    With ``convert`` the export is also converted to COCO and the conversion
    declared as an input (which blocks promotion in this version).
    """

    world = mfx.make_world(root / "w")
    ids = []
    for rec, path in stores.items():
        mfx.insert_dataset(world["registry"], f"ds_{rec}", path, kind="source_recording", use="training")
        ids.append(f"ds_{rec}")
    mfx.insert_dataset(world["registry"], "set_merged", merged, kind="derived_training_merge", use="training")
    conn = sqlite3.connect(str(world["registry"]))
    conn.execute("UPDATE training_sets SET dataset_ids_json = ? WHERE set_id = ?",
                 (json.dumps(sorted([*ids, "set_merged"])), mfx.SET_ID))
    conn.commit()
    conn.close()
    document = mfx.manifest_copy(world, held_out_recordings=["recC"])
    document["inputs"] = [document["inputs"][0], {
        "role": inputs.ROLE_MERGED_TRAINING_ZARR, "input_key": "set_merged", "presence": "present",
        "current_path": str(merged), "recorded_digest": tree_digest(merged)}]
    if convert:
        document["inputs"].append(conversion_input(merged, root / "coco_conversion"))
    world.update(merged=merged, stores=stores, document=document)
    return world


def registry_shaped_world(root: Path, *, convert: bool = False) -> dict[str, Any]:
    """Stores shaped like the real ones (no ``dataset_id`` attribute), registered by ``Registry.scan_zarr``.

    0 of 153 real ``*_training.zarr`` stores carry a ``dataset_id`` attribute;
    the registry names them ``<session_uuid>:z<hash>``. The export runs with
    ``--registry`` (as the real workflow does), takes those ids and registers
    itself as a ``derived_training_merge`` dataset.
    """

    from fisheye.registry.db import Registry

    stores = reviewed_stores(root)
    for rec, path in stores.items():
        group = zarr.open_group(str(path), mode="r+", use_consolidated=False)
        del group.attrs["dataset_id"]
        group.attrs.update({"session_uuid": rec, "zarr_use": "training"})
    world = mfx.make_world(root / "w")
    registry = Registry(world["registry"])
    try:
        ids = {rec: registry.scan_zarr(path) for rec, path in stores.items()}
    finally:
        registry.close()
    conn = sqlite3.connect(str(world["registry"]))
    conn.executemany("UPDATE datasets SET artifact_kind = 'source_recording', zarr_use = 'training' "
                     "WHERE dataset_id = ?", [(dataset_id,) for dataset_id in ids.values()])
    conn.commit()
    conn.close()
    merged = root / "datasets" / "set_merged.zarr"
    export(stores, merged, registry=world["registry"])
    conn = sqlite3.connect(str(world["registry"]))
    merged_id = conn.execute("SELECT dataset_id FROM datasets WHERE zarr_path = ?", (str(merged),)).fetchone()[0]
    assert conn.execute("SELECT artifact_kind FROM datasets WHERE dataset_id = ?", (merged_id,)).fetchone()[0] == (
        "derived_training_merge")
    conn.execute("UPDATE training_sets SET dataset_ids_json = ? WHERE set_id = ?",
                 (json.dumps(sorted([*ids.values(), merged_id])), mfx.SET_ID))
    conn.commit()
    conn.close()
    document = mfx.manifest_copy(world, held_out_recordings=["recC"])
    document["inputs"] = [document["inputs"][0], {
        "role": inputs.ROLE_MERGED_TRAINING_ZARR, "input_key": merged_id, "presence": "present",
        "current_path": str(merged), "recorded_digest": tree_digest(merged)}]
    if convert:
        document["inputs"].append(conversion_input(merged, root / "coco_conversion"))
    world.update(merged=merged, stores=stores, document=document, dataset_ids=ids)
    return world
