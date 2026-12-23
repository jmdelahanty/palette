"""A temporary registry with one registered promptable-model training set, and its manifest.

Everything lives under the test's ``tmp_path``; the registry is a copy of the
empty current-schema template.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable

from fisheye.registry import promptable_mask_models as models
from fisheye.registry import training_run_inputs as inputs
from fisheye.registry.recording_identity_authority import canonical_dataset_path_hash
from fisheye.shared.training_selection_digest import (
    TRAINING_SELECTION_DIGEST_SCHEMA_ID,
    build_selection_receipt,
)
from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template

SAM3_COMMIT = "f6e51f59500a87c576c2df2323ce56b9fd7a12de"
PATCH_SHA = "1" * 64
RUN_ID = "subject_masks_promptable_run_001"
SET_ID = "subject_masks_promptable_set_001"
CONTRACT = "orange_mono_pynvvc_luma_uint8_v1"
CROP = 64


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _store(path: Path, payload: bytes) -> Path:
    _write(path / "zarr.json", b'{"zarr_format": 3, "node_type": "group"}')
    _write(path / "crop_runs" / "c" / "chunk", payload)
    return path


def insert_dataset(registry_path: Path, dataset_id: str, zarr_path: Path, *, kind: str, use: str) -> None:
    conn = sqlite3.connect(str(registry_path))
    try:
        conn.execute(
            "INSERT INTO datasets (dataset_id, zarr_path, artifact_kind, zarr_use, path_hash, "
            "created_utc, last_seen_utc, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'active')",
            (dataset_id, str(zarr_path), kind, use, canonical_dataset_path_hash(zarr_path),
             "2026-12-22T00:00:00+00:00", "2026-12-22T00:00:00+00:00"),
        )
        conn.commit()
    finally:
        conn.close()


def selection_digest(seed: str) -> dict[str, Any]:
    """A training-time digest as an export would record it (values are not re-hashed)."""

    return {"digest_schema_id": TRAINING_SELECTION_DIGEST_SCHEMA_ID,
            "tree_sha256": hashlib.sha256(seed.encode()).hexdigest(), "file_count": 4, "byte_count": 4096}


def write_receipt(path: Path, stores: dict[str, Path], *, rows=(0, 1, 2)) -> dict[str, str]:
    """An export receipt holding a selection digest per store; returns its {path, sha256}."""

    selections = [
        {"dataset_id": dataset_id, "store_path": str(store), **selection_digest(dataset_id),
         "coverage": {"schema": TRAINING_SELECTION_DIGEST_SCHEMA_ID, "dataset_id": dataset_id,
                      "target_label_schema_id": "subject_v1_lr",
                      "runs": [{"refined_run": "refined_reviewed", "rows": list(rows)}]}}
        for dataset_id, store in stores.items()
    ]
    receipt = build_selection_receipt(selections, export_tool="test_export", created_at_utc="2026-12-22T00:00:00Z")
    _write(path, json.dumps(receipt, sort_keys=True).encode())
    return {"path": str(path), "sha256": sha(path)}


def store_input(dataset_id: str, path: Path, *, receipt: dict[str, str] | None = None,
                recorded: bool = True) -> dict[str, Any]:
    item: dict[str, Any] = {"role": inputs.ROLE_TRAINING_STORE, "input_key": dataset_id,
                            "presence": "present", "current_path": str(path)}
    if recorded:
        item["recorded_digest"] = selection_digest(dataset_id)
        item["coverage"] = {"dataset_id": dataset_id,
                            "runs": [{"refined_run": "refined_reviewed", "rows": [0, 1, 2]}]}
        item["evidence"] = {"export_receipt": dict(receipt)}
    else:
        item["training_time_digest"] = "not_recorded"
    return item


def make_world(tmp_path: Path, *, make_store: Callable[[Path, bytes], Path] = _store) -> dict[str, Any]:
    """A registry with training set SET_ID over two registered stores, and a manifest.

    ``make_store(path, payload)`` builds each store (default: two small files).
    """

    registry_path = tmp_path / "registry.sqlite"
    registry = registry_from_empty_template(registry_path)
    store_a = make_store(tmp_path / "recordings" / "recA" / "zarr" / "recA_training.zarr", b"a")
    store_b = make_store(tmp_path / "recordings" / "recB" / "zarr" / "recB_recovered_training.zarr", b"b")
    try:
        registry.upsert_training_set(
            set_id=SET_ID, name="promptable test set", task_type=models.TASK_TYPE,
            query_filter=None, dataset_ids=["ds_a", "ds_b"],
        )
    finally:
        registry.close()
    insert_dataset(registry_path, "ds_a", store_a, kind="source_recording", use="training")
    insert_dataset(registry_path, "ds_b", store_b, kind="recovered_training_derivative",
                   use="recovered_training")

    receipt = write_receipt(tmp_path / "exports" / "selection_receipt.json", {"ds_a": store_a, "ds_b": store_b})
    files = tmp_path / "models"
    weights = _write(files / "finetuned_state.pt", b"fine-tuned state")
    base = _write(files / "sam3.pt", b"base checkpoint")
    config = _write(files / "resolved_config.yaml", b"trainer: resolved\n")
    metrics = _write(files / "metrics.json", b'{"val_iou": 0.9}\n')
    env = tmp_path / "envs" / "sam3" / "f6e51f59500a"
    identity = _write(env / "IDENTITY.json", json.dumps({
        "schema": "sam3.env_identity.v1", "commit": SAM3_COMMIT, "local_patch_sha256": PATCH_SHA,
    }).encode())
    python = _write(env / "env" / "bin" / "python", b"#!/bin/sh\n")
    python.chmod(0o755)
    (env / "sam3").mkdir()
    manifest = {
        "schema": models.MANIFEST_SCHEMA,
        "run_id": RUN_ID,
        "set_id": SET_ID,
        "status": "awaiting_promotion",
        "model": {"path": str(weights), "sha256": sha(weights)},
        "base_weights": {"path": str(base), "sha256": sha(base)},
        "trainer_config": {"path": str(config), "sha256": sha(config)},
        "metrics": {"path": str(metrics), "sha256": sha(metrics)},
        "final_metrics": {"val_iou": 0.9},
        "sam3": {"commit": SAM3_COMMIT, "local_patch_sha256": PATCH_SHA},
        "environment": {"identity_path": str(identity), "identity_sha256": sha(identity),
                        "python": str(python), "pythonpath": str(env / "sam3")},
        "prompt_recipe_id": "sam3_text_prompts_v1",
        "eye_assignment_method": "subject_eye_instances_mask_heading_assignment_v2",
        "held_out_recordings": ["recC"],
        "trained_on_crops": [{"roi_height": CROP, "roi_width": CROP, "pixel_contract": CONTRACT}],
        "training_lineage": [
            {"job_id": "lsf:100", "launcher_sha256": "2" * 64, "first_epoch": 0, "last_epoch": 9,
             "resumed_from_sha256": None},
            {"job_id": "lsf:101", "launcher_sha256": "3" * 64, "first_epoch": 10, "last_epoch": 19,
             "resumed_from_sha256": "4" * 64},
        ],
        "inputs": [
            {"role": inputs.ROLE_BASE_WEIGHTS, "input_key": "sam3_base", "presence": "present",
             "current_path": str(base)},
            store_input("ds_a", store_a, receipt=receipt),
            store_input("ds_b", store_b, receipt=receipt),
        ],
    }
    return {"receipt": receipt, "tmp": tmp_path, "registry": registry_path, "manifest": manifest, "weights": weights,
            "base": base, "identity": identity, "store_a": store_a, "store_b": store_b, "env": env}


def manifest_copy(world: dict[str, Any], **changes: Any) -> dict[str, Any]:
    document = copy.deepcopy(world["manifest"])
    document.update(changes)
    return document


def write_manifest(world: dict[str, Any], document: dict[str, Any], name: str = "manifest.json") -> Path:
    path = world["tmp"] / name
    path.write_text(json.dumps(document, indent=2, sort_keys=True))
    return path


def counts(registry_path: Path, run_id: str = RUN_ID) -> tuple[int, int, int]:
    conn = sqlite3.connect(str(registry_path))
    try:
        return tuple(
            conn.execute(f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", (run_id,)).fetchone()[0]
            for table in ("training_runs", inputs.TABLE, "training_models")
        )
    finally:
        conn.close()
