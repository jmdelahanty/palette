"""training_run_inputs (migration 083) and the historical input backfill."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from fisheye.registry import training_run_inputs as inputs
from fisheye.registry.db import Registry
from fisheye.registry.migrations import ADDITIVE_MIGRATIONS, LATEST_MIGRATION_VERSION
from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID, inventory_tree
from fisheye.utils import backfill_training_run_inputs as tool


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _zarr(path: Path, payload: bytes = b"chunk") -> Path:
    (path / "images").mkdir(parents=True)
    (path / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group"}')
    (path / "images" / "c0").write_bytes(payload)
    return path


def _run(registry_path: Path, run_id: str, manifest: Path) -> None:
    registry = Registry(registry_path)
    try:
        registry.record_training_run(
            run_id=run_id, set_id=f"{run_id}_set", task_type="detect", config_path=None,
            manifest_path=manifest, model_path=None, metrics_path=None,
            manifest_sha256=_sha(manifest), status="success", final_metrics={},
        )
    finally:
        registry.close()


def _manifest(path: Path, merged_zarr: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"merged_export": {"zarr_path": merged_zarr}}))
    return path


@pytest.fixture
def world(tmp_path: Path) -> dict:
    store = tmp_path / "groups" / "training"
    legacy = tmp_path / "nvme1" / "training"
    registry = tmp_path / "registry.sqlite"
    # moved: recorded on the legacy root, present on the store.
    _zarr(store / "datasets" / "moved" / "zarr" / "moved_merged.zarr", b"moved")
    _run(registry, "moved", _manifest(tmp_path / "m" / "moved.json",
                                      str(legacy / "datasets" / "moved" / "zarr" / "moved_merged.zarr")))
    # on_store: recorded on the store already.
    on_store = _zarr(store / "datasets" / "on" / "zarr" / "on_merged.zarr", b"on")
    _run(registry, "on_store", _manifest(tmp_path / "m" / "on.json", str(on_store)))
    # elsewhere: recorded on durable storage outside the training root (pose_head_192).
    elsewhere = _zarr(tmp_path / "groups" / "recordings" / ".bench" / "e_merged.zarr", b"else")
    _run(registry, "elsewhere", _manifest(tmp_path / "m" / "else.json", str(elsewhere)))
    # lost: recorded on the legacy root, present nowhere.
    _run(registry, "lost", _manifest(tmp_path / "m" / "lost.json",
                                     str(legacy / "datasets" / "lost" / "zarr" / "lost_merged.zarr")))
    # tampered: the manifest changed after the run was registered.
    tampered = _manifest(tmp_path / "m" / "tampered.json", str(on_store))
    _run(registry, "tampered", tampered)
    tampered.write_text(json.dumps({"merged_export": {"zarr_path": str(on_store)}, "edited": True}))
    return {"registry": registry, "store": store, "legacy": legacy, "tmp": tmp_path}


def _plan(world: dict, **kwargs):
    return tool.plan(world["registry"], store_root=world["store"], legacy_root=world["legacy"],
                     durable_root=world["tmp"] / "groups", recorded_utc="2026-12-03T00:00:00+00:00",
                     **kwargs)


def test_migration_083_is_additive_and_creates_the_table(tmp_path: Path) -> None:
    assert 83 in ADDITIVE_MIGRATIONS
    assert LATEST_MIGRATION_VERSION >= 83
    registry = Registry(tmp_path / "r.sqlite")
    try:
        assert inputs.table_exists(registry.conn)
        columns = {row[1] for row in registry.conn.execute(f"PRAGMA table_info({inputs.TABLE})")}
    finally:
        registry.close()
    assert {"recorded_path", "current_path", "presence", "tree_sha256", "evidence_json"} <= columns


def test_a_present_row_needs_a_digest_and_rows_are_written_once(world: dict) -> None:
    con = sqlite3.connect(world["registry"])
    con.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute(f"INSERT INTO {inputs.TABLE} (run_id, role, input_key, presence, current_path,"
                    " recorded_by, recorded_utc) VALUES ('moved', 'merged_training_zarr', 'merged',"
                    " 'present', '/x', 't', 'now')")
    item = inputs.TrainingRunInput(
        run_id="moved", role=inputs.ROLE_MERGED_TRAINING_ZARR, input_key="merged",
        recorded_path="/nvme1/x", current_path=None, presence=inputs.ABSENT, digest_schema_id=None,
        tree_sha256=None, file_count=None, byte_count=None, recorded_by="t", recorded_utc="now",
    )
    inputs.insert(con, item)
    with pytest.raises(inputs.TrainingRunInputError, match="already records"):
        inputs.insert(con, item)
    with pytest.raises(sqlite3.IntegrityError):  # foreign key to training_runs
        inputs.insert(con, inputs.TrainingRunInput(**{**item.__dict__, "run_id": "no_such_run"}))
    con.close()


def test_plan_maps_moved_inputs_records_lost_ones_and_skips_tampered_manifests(world: dict) -> None:
    planned, skipped = _plan(world)
    by_run = {item.run_id: item for item in planned}

    moved = by_run["moved"].row
    assert moved["presence"] == inputs.PRESENT
    assert moved["recorded_path"].startswith(str(world["legacy"]))  # kept verbatim
    assert moved["current_path"] == str(world["store"] / "datasets" / "moved" / "zarr" / "moved_merged.zarr")
    assert moved["digest_schema_id"] == TREE_DIGEST_SCHEMA_ID
    assert moved["tree_sha256"] == inventory_tree(Path(moved["current_path"])).tree_sha256
    assert json.loads(moved["evidence_json"])["resolved_by"] == "legacy_root_mapping"

    assert json.loads(by_run["on_store"].row["evidence_json"])["resolved_by"] == "recorded_path"
    assert by_run["elsewhere"].row["presence"] == inputs.PRESENT
    assert by_run["elsewhere"].row["current_path"] == by_run["elsewhere"].row["recorded_path"]

    lost = by_run["lost"].row
    assert lost["presence"] == inputs.ABSENT and lost["current_path"] is None
    assert json.loads(lost["evidence_json"])["searched"]

    assert skipped == [{"run_id": "tampered", "reason": "manifest_sha256_mismatch",
                        "registered": skipped[0]["registered"], "actual": skipped[0]["actual"]}]


def test_copy_verification_is_attached_but_the_digest_is_recomputed(world: dict) -> None:
    current = world["store"] / "datasets" / "moved" / "zarr" / "moved_merged.zarr"
    report = world["tmp"] / "verification.json"
    report.write_text(json.dumps({"schema": "palette.merged_training_copy_verification.v1", "runs": [
        {"run_id": "moved", "verdict": "identical",
         "groups": {"path": str(current), "sha256": "a" * 64},
         "nvme1": {"path": "/nvme1/x", "sha256": "a" * 64}}]}))
    planned, _ = _plan(world, copy_verification=report)
    moved = next(item for item in planned if item.run_id == "moved").row
    check = json.loads(moved["evidence_json"])["copy_verification"]
    assert check["verdict"] == "identical" and check["matches_current_path"] is True
    assert check["report"]["sha256"] == _sha(report)
    assert moved["tree_sha256"] == inventory_tree(current).tree_sha256  # never copied from the report


def test_apply_inserts_rows_and_a_replan_finds_them_recorded(world: dict) -> None:
    planned, _ = _plan(world)
    assert tool.apply_plan(world["registry"], planned) == {
        "operation": "backfill_training_run_inputs", "rows_inserted": 4}
    replanned, skipped = _plan(world)
    assert replanned == []
    assert sorted(entry["reason"] for entry in skipped) == [
        "already_recorded", "already_recorded", "already_recorded", "already_recorded",
        "manifest_sha256_mismatch"]


def test_apply_refuses_a_row_recorded_since_planning_and_rolls_back(world: dict) -> None:
    planned, _ = _plan(world)
    tool.apply_plan(world["registry"], [item for item in planned if item.run_id == "lost"])
    with pytest.raises(tool.StaleInputsPlanError, match="already records"):
        tool.apply_plan(world["registry"], planned)
    con = sqlite3.connect(world["registry"])
    assert con.execute(f"SELECT COUNT(*) FROM {inputs.TABLE}").fetchone()[0] == 1
    con.close()


def test_registry_without_migration_083_is_refused_and_never_migrated(world: dict, capsys) -> None:
    older = world["tmp"] / "older.sqlite"
    shutil.copy(world["registry"], older)
    con = sqlite3.connect(older)
    con.execute(f"DROP TABLE {inputs.TABLE}")
    con.commit()
    con.close()
    before = _sha(older)
    assert tool.main(["--registry", str(older), "--store-root", str(world["store"]),
                      "--legacy-root", str(world["legacy"]), "--durable-root", str(world["tmp"] / "groups")]) == 3
    assert "apply migration 083 first" in capsys.readouterr().err
    assert _sha(older) == before
    planned, _ = _plan(world)
    with pytest.raises(tool.MissingTrainingRunInputsTableError):
        tool.apply_plan(older, planned)


def test_dry_run_leaves_the_registry_unchanged(world: dict, capsys) -> None:
    before = _sha(world["registry"])
    assert tool.main(["--registry", str(world["registry"]), "--store-root", str(world["store"]),
                      "--legacy-root", str(world["legacy"]), "--durable-root", str(world["tmp"] / "groups")]) == 0
    assert _sha(world["registry"]) == before
    report = json.loads(capsys.readouterr().out)
    assert report["summary"] == {"planned": {"present": 3, "absent": 1},
                                 "skipped": {"manifest_sha256_mismatch": 1}}


def test_apply_publishes_through_the_shadow_gateway(world: dict, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    receipts = world["tmp"] / "receipts"
    assert tool.main(["--registry", str(world["registry"]), "--store-root", str(world["store"]),
                      "--legacy-root", str(world["legacy"]), "--durable-root", str(world["tmp"] / "groups"), "--apply",
                      "--backup", str(world["tmp"] / "backup.sqlite"),
                      "--receipt-dir", str(receipts)]) == 0
    receipt = json.loads(next(receipts.glob("receipt_*.json")).read_text())
    assert receipt["schema_id"] == tool.RECEIPT_SCHEMA
    assert receipt["publication"]["mutation_result"]["rows_inserted"] == 4
    assert (world["tmp"] / "backup.sqlite").exists()
    con = sqlite3.connect(world["registry"])
    assert con.execute(f"SELECT COUNT(*) FROM {inputs.TABLE}").fetchone()[0] == 4
    con.close()


def test_apply_refuses_inside_an_lsf_job(world: dict, monkeypatch) -> None:
    monkeypatch.setenv("LSB_JOBID", "1")
    before = _sha(world["registry"])
    assert tool.main(["--registry", str(world["registry"]), "--store-root", str(world["store"]),
                      "--legacy-root", str(world["legacy"]), "--durable-root", str(world["tmp"] / "groups"), "--apply",
                      "--backup", str(world["tmp"] / "b.sqlite"),
                      "--receipt-dir", str(world["tmp"] / "r")]) == 2
    assert _sha(world["registry"]) == before
