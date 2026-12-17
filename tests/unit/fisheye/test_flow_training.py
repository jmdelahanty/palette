"""Cluster training: plan pins inputs by content; node refuses drift; register is unselectable."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3

import pandas as pd
import pytest
import torch
import yaml

from fisheye.flow import training as flow
from fisheye.flow.config import FlowConfigError
from fisheye.flow.lsf import IMAGE_SHA256_FILE, AttemptResult
from fisheye.registry.db import Registry
from fisheye.registry.model_resolution import TargetProfile, load_candidates
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
from fisheye.training.training_run_shared import BEST_CHECKPOINT_METRICS_SOURCE

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMIT = "c" * 40
ENV_LOCK = "e" * 64
NOW = "2026-12-03T12:00:00+00:00"
_ROWS = [[1, 0.90, 0.88, 0.93, 0.60], [2, 0.95, 0.94, 0.97, 0.71], [3, 0.94, 0.93, 0.96, 0.69]]
_COLUMNS = ["epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _zarr(path: Path, payload: bytes) -> Path:
    (path / "images").mkdir(parents=True)
    (path / "zarr.json").write_text('{"zarr_format": 3, "node_type": "group"}')
    (path / "images" / "c0").write_bytes(payload)
    return path


@pytest.fixture
def world(tmp_path: Path) -> dict:
    groups = tmp_path / "groups"
    sif = groups / "images" / "palette-test.sif"
    sif.parent.mkdir(parents=True)
    sif.write_bytes(b"image bytes")
    weights = groups / "weights" / "yolo11n.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"base weights")
    dataset_dir = groups / "training" / "datasets" / "set_v001"
    zarr = _zarr(dataset_dir / "zarr" / "merged.zarr", b"frames")
    config_path = dataset_dir / "set_v001.yaml"
    config_path.write_text(yaml.safe_dump({
        "train": "./dummy_train.txt", "val": "./dummy_val.txt", "nc": 1, "names": ["fish"],
        "datasets": {"merged": {"zarr_path": "/nvme1/training/datasets/set_v001/zarr/merged.zarr",
                                "source_type": "refined", "input_format": "gray"}},
        "task": "detect", "random_seed": 42,
        "training_params": {"model": "yolo11n.pt", "epochs": 100, "batch": 256, "imgsz": 640, "lr0": 0.002,
                            "momentum": 0.9, "weight_decay": 0.0005, "patience": 10, "device": "0"},
    }, sort_keys=False))
    manifest = dataset_dir / "set_v001.manifest.json"
    manifest.write_text(json.dumps({"set_id": "set_v001", "task": "detect"}))
    registry_path = tmp_path / "registry.sqlite"
    registry = Registry(registry_path)
    try:
        registry.upsert_training_set(set_id="set_v001", name="set_v001", task_type="detect",
                                     query_filter={}, dataset_ids=["d1"])
    finally:
        registry.close()
    config = flow.parse_training_config({
        "schema": flow.CONFIG_SCHEMA,
        "flow_root": str(groups / "flow"),
        "registry": str(registry_path),
        "backup_dir": str(tmp_path / "backups"),
        "ops_deployment": str(tmp_path / "ops"),
        "models_root": str(groups / "models"),
        "durable_root": str(groups),
        "lsf": {"submit_host": "login1-citrus-poller", "queue": "gpu_l4", "gpu": "num=1",
                "ncores": 8, "walltime": "6:00"},
    })
    request = {
        "schema": flow.REQUEST_SCHEMA, "task": "detect", "run_name": "canary",
        "config_path": str(config_path), "manifest_path": str(manifest),
        "dataset_paths": {"merged": str(zarr)},
        "base_weights": {"path": str(weights), "sha256": _sha(weights)},
        "image": {"sif_path": str(sif), "sif_sha256": _sha(sif), "image_digest": "sha256:" + "d" * 64,
                  "palette_commit": COMMIT, "env_lock_sha256": ENV_LOCK},
        "recipe_overrides": {"batch": 128}, "override_reason": "L4 has 24 GB",
    }
    identity = {"schema": "palette.image_identity.v1", "palette_commit": COMMIT, "env_lock_sha256": ENV_LOCK,
                "env_image_digest": "sha256:" + "f" * 64, "build_time": NOW}
    return {"tmp": tmp_path, "groups": groups, "config": config, "request": request, "identity": identity,
            "zarr": zarr, "sif": sif, "registry": registry_path}


def _plan(world: dict, request: dict | None = None):
    return flow.build_plan(world["config"], request or world["request"],
                           identity_reader=lambda _sif: world["identity"], now=NOW)


def _written(world: dict) -> tuple[str, Path, dict]:
    plan, frozen = _plan(world)
    plan_id, plan_path = flow.write_plan(world["config"], plan, frozen)
    return plan_id, plan_path, json.loads(plan_path.read_text())


def _fake_trainer(seen: dict):
    def trainer(args) -> int:
        seen["args"] = args
        seen["registry_writes_disabled"] = __import__("os").environ.get(REGISTRY_WRITES_DISABLED_ENV)
        print("ultralytics chatter that must not reach result.json")
        run_dir = Path(args.project) / args.run_name
        (run_dir / "weights").mkdir(parents=True)
        pd.DataFrame(_ROWS, columns=_COLUMNS).to_csv(run_dir / "results.csv", index=False)
        best = dict(zip(_COLUMNS[1:], _ROWS[1][1:]))
        torch.save({"epoch": -1, "train_metrics": best}, run_dir / "weights" / "best.pt")
        torch.save({"epoch": 2}, run_dir / "weights" / "last.pt")
        return 0
    return trainer


def _node(world: dict, plan_path: Path, plan: dict, attempt: Path, *, trainer=None, sif_sha=None):
    attempt.mkdir(parents=True, exist_ok=True)
    seen: dict = {}
    code, receipt = flow.node(
        plan_path, attempt,
        environ={"PALETTE_IMAGE_SHA256": sif_sha or plan["image"]["sif_sha256"], "LSB_JOBID": "99"},
        trainer=trainer or _fake_trainer(seen), identity_loader=lambda: world["identity"],
    )
    return code, receipt, seen


# --- config and plan ---------------------------------------------------------


def test_training_config_needs_a_gpu_and_durable_roots(world: dict) -> None:
    raw = {"schema": flow.CONFIG_SCHEMA, "flow_root": "/groups/johnson/flow", "registry": "/r.sqlite",
           "backup_dir": "/b", "ops_deployment": "/o", "models_root": "/groups/johnson/models",
           "durable_root": "/groups/johnson", "lsf": {"submit_host": "h"}}
    with pytest.raises(FlowConfigError, match="lsf.gpu"):
        flow.parse_training_config(raw)
    with pytest.raises(FlowConfigError, match="under durable_root"):
        flow.parse_training_config({**raw, "flow_root": "/tmp/flow", "lsf": {"submit_host": "h", "gpu": "num=1"}})


def test_plan_pins_every_input_by_content_and_freezes_the_config(world: dict) -> None:
    plan_id, plan_path, plan = _written(world)
    assert plan["plan_id"] == plan_id and plan_path.parent.name == plan_id
    assert plan["run_id"] == "canary_detect_20261203"
    assert plan["run_dir"] == str(world["groups"] / "models" / "detect" / "set_v001" / plan["run_id"])
    dataset = plan["inputs"]["datasets"]["merged"]
    assert dataset["recorded_path"].startswith("/nvme1/")  # what the config said, kept
    assert dataset["path"] == str(world["zarr"])
    assert dataset["digest_schema_id"] == "palette.tree_sha256.path_size_content.v1"
    assert plan["recipe_overrides"] == {"values": {"batch": 128}, "previous": {"batch": 256},
                                        "reason": "L4 has 24 GB"}
    assert plan["image"]["identity"]["palette_commit"] == COMMIT
    frozen = yaml.safe_load(Path(plan["inputs"]["config"]["frozen_path"]).read_text())
    assert frozen["training_params"]["model"] == plan["inputs"]["base_weights"]["path"]
    assert frozen["training_params"]["batch"] == 128
    assert frozen["datasets"]["merged"]["zarr_path"] == str(world["zarr"])
    assert Path(frozen["train"]).is_file() and Path(frozen["train"]).is_relative_to(plan_path.parent)
    assert plan["inputs"]["config"]["frozen_sha256"] == _sha(Path(plan["inputs"]["config"]["frozen_path"]))
    with pytest.raises(FileExistsError):
        flow.write_plan(world["config"], *_plan(world))  # the same plan is never rewritten


@pytest.mark.parametrize(("change", "message"), [
    (lambda r: r["image"].update(sif_sha256="0" * 64), "image sha256 is"),
    (lambda r: r["image"].update(palette_commit="a" * 40), "palette_commit"),
    (lambda r: r["base_weights"].update(sha256="0" * 64), "base weights sha256"),
    (lambda r: r.update(recipe_overrides={"lr0": 0.1}), "may only set"),
    (lambda r: r.update(override_reason=""), "override_reason"),
    (lambda r: r.update(dataset_paths={"merged": "/elsewhere/merged.zarr"}), "must be under"),
    (lambda r: r.update(run_name="bad name"), "run_name"),
])
def test_plan_refuses_unpinned_or_unsafe_requests(world: dict, change, message) -> None:
    request = json.loads(json.dumps(world["request"]))
    change(request)
    with pytest.raises(flow.TrainingPlanError, match=message):
        _plan(world, request)


def test_plan_refuses_a_run_that_exists(world: dict) -> None:
    plan, _frozen = _plan(world)
    Path(plan["run_dir"]).mkdir(parents=True)
    with pytest.raises(flow.TrainingPlanError, match="output directory already exists"):
        _plan(world)


# --- node --------------------------------------------------------------------


def test_node_trains_with_registry_writes_off_and_binds_best_pt(world: dict, capfd) -> None:
    _plan_id, plan_path, plan = _written(world)
    code, receipt, seen = _node(world, plan_path, plan, world["tmp"] / "attempt-1")
    assert code == 0 and receipt["status"] == "success"
    assert seen["registry_writes_disabled"] == "1"
    assert seen["args"].log_registry is False and seen["args"].export_onnx is False
    assert seen["args"].config_path == plan["inputs"]["config"]["frozen_path"]
    assert receipt["plan_sha256"] == _sha(plan_path)
    metrics = receipt["outputs"]["metrics"]
    assert metrics["mAP50_95"] == pytest.approx(0.71) and metrics["best_epoch"] == 2
    assert metrics["metrics_source"] == BEST_CHECKPOINT_METRICS_SOURCE
    best = receipt["outputs"]["files"]["best_pt"]
    assert best["sha256"] == _sha(Path(best["path"]))
    assert {check["role"] for check in receipt["inputs_verified"]} == {"config", "manifest", "base_weights", "dataset"}
    assert "chatter" in (world["tmp"] / "attempt-1" / "trainer.log").read_text()
    assert "chatter" not in capfd.readouterr().out
    assert json.loads((world["tmp"] / "attempt-1" / "receipt.json").read_text()) == receipt


@pytest.mark.parametrize("crash", [False, True], ids=["trained", "trainer-raised"])
@pytest.mark.parametrize("previous", [None, "0"], ids=["unset", "set"])
def test_node_restores_the_registry_writes_setting_after_training(
    world: dict, monkeypatch, previous, crash
) -> None:
    # node() runs the trainer in-process; a leaked "1" disabled registry writes
    # for every later test in the same pytest worker.
    if previous is None:
        monkeypatch.delenv(REGISTRY_WRITES_DISABLED_ENV, raising=False)
    else:
        monkeypatch.setenv(REGISTRY_WRITES_DISABLED_ENV, previous)
    seen: dict = {}
    fake = _fake_trainer(seen)

    def trainer(args) -> int:
        code = fake(args)
        if crash:
            raise RuntimeError("trainer crashed")
        return code

    _plan_id, plan_path, plan = _written(world)
    code, _receipt, _ = _node(world, plan_path, plan, world["tmp"] / "attempt-1", trainer=trainer)
    assert code == (1 if crash else 0)
    assert seen["registry_writes_disabled"] == "1"  # off while the trainer ran
    assert os.environ.get(REGISTRY_WRITES_DISABLED_ENV) == previous  # caller's value afterwards


def test_node_refuses_a_dataset_changed_since_planning(world: dict) -> None:
    _plan_id, plan_path, plan = _written(world)
    (world["zarr"] / "images" / "c0").write_bytes(b"relabelled frames")
    called = []
    code, receipt, _ = _node(world, plan_path, plan, world["tmp"] / "attempt-1",
                             trainer=lambda args: called.append(args) or 0)
    assert code == flow.EXIT_REFUSED and receipt["status"] == "refused"
    assert "changed since planning" in receipt["error"] and called == []


def test_node_refuses_an_image_the_job_did_not_verify(world: dict) -> None:
    _plan_id, plan_path, plan = _written(world)
    code, receipt, seen = _node(world, plan_path, plan, world["tmp"] / "attempt-1", sif_sha="0" * 64)
    assert code == flow.EXIT_REFUSED and "verified image sha256" in receipt["error"]
    assert "args" not in seen


def test_node_records_a_failed_run_without_outputs(world: dict) -> None:
    _plan_id, plan_path, plan = _written(world)
    code, receipt, _ = _node(world, plan_path, plan, world["tmp"] / "attempt-1", trainer=lambda args: 1)
    assert code == 1 and receipt["status"] == "failed" and "outputs" not in receipt


# --- ws1 steps ---------------------------------------------------------------


def _attempt_ran(world: dict, plan_path: Path, plan: dict) -> Path:
    attempt = plan_path.parent / "train" / "attempt-1"
    code, _receipt, _ = _node(world, plan_path, plan, attempt)
    (attempt / "exit_code").write_text(f"{code}\n")
    (attempt / IMAGE_SHA256_FILE).write_text(plan["image"]["sif_sha256"] + "\n")
    return attempt


def test_train_submits_the_node_step_in_the_pinned_image_and_writes_the_sentinel(world: dict) -> None:
    plan_id, plan_path, plan = _written(world)
    attempt = _attempt_ran(world, plan_path, plan)
    calls = []

    def run(step_dir, **kwargs):
        calls.append(kwargs)
        return AttemptResult(attempt, "99", 0, None, "job reported")

    assert flow.train(world["config"], plan_id, run=run) == 0
    kwargs = calls[0]
    assert kwargs["container"].sif_sha256 == plan["image"]["sif_sha256"]
    assert kwargs["settings"].gpu == "num=1" and kwargs["settings"].queue == "gpu_l4"
    assert kwargs["argv"][:3] == ["-m", "fisheye.flow.training", "node"]
    done = json.loads((plan_path.parent / "train.done.json").read_text())
    assert done["receipt_sha256"] == _sha(attempt / "receipt.json")


def test_train_writes_no_sentinel_when_the_node_image_check_disagrees(world: dict) -> None:
    plan_id, plan_path, plan = _written(world)
    attempt = _attempt_ran(world, plan_path, plan)
    (attempt / IMAGE_SHA256_FILE).write_text("0" * 64 + "\n")
    assert flow.train(world["config"], plan_id,
                      run=lambda step_dir, **kw: AttemptResult(attempt, "99", 0, None, "ok")) == flow.EXIT_REFUSED
    assert not (plan_path.parent / "train.done.json").exists()


def _publish_to_copy(world: dict):
    def publish(*, canonical_registry, backup_path, mutate):
        shutil.copy(canonical_registry, backup_path.parent.mkdir(parents=True, exist_ok=True) or backup_path)
        result = mutate(Path(canonical_registry))
        return type("Publication", (), {"to_json": lambda self: {"mutation_result": result}})()
    return publish


def test_register_records_the_run_unselectable_with_its_provenance(world: dict, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    plan_id, plan_path, plan = _written(world)
    attempt = _attempt_ran(world, plan_path, plan)
    assert flow.train(world["config"], plan_id,
                      run=lambda step_dir, **kw: AttemptResult(attempt, "99", 0, None, "ok")) == 0
    assert flow.register(world["config"], plan_id, publish=_publish_to_copy(world)) == 0

    con = sqlite3.connect(world["registry"])
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT * FROM training_runs WHERE run_id = ?", (plan["run_id"],)).fetchone()
    con.close()
    assert row["status"] == flow.REGISTERED_STATUS
    assert row["model_sha256"] == json.loads((attempt / "receipt.json").read_text())["outputs"]["files"]["best_pt"]["sha256"]
    invocation = json.loads(row["invocation_json"])["cluster_training"]
    assert invocation["plan_id"] == plan_id and invocation["plan_sha256"] == _sha(plan_path)
    assert invocation["inputs"]["datasets"]["merged"]["tree_sha256"] == plan["inputs"]["datasets"]["merged"]["tree_sha256"]
    assert json.loads(row["final_metrics_json"])["metrics_source"] == BEST_CHECKPOINT_METRICS_SOURCE

    registry = Registry(world["registry"])
    try:
        target = TargetProfile(*(["r1"] + [None] * 12))
        assert load_candidates(registry, target=target, task="detect", set_id_filter=None,
                               include_non_success=False) == []
    finally:
        registry.close()
    assert (plan_path.parent / "register.done.json").exists()


def test_register_refuses_outputs_changed_after_training(world: dict, monkeypatch) -> None:
    monkeypatch.delenv("LSB_JOBID", raising=False)
    plan_id, plan_path, plan = _written(world)
    attempt = _attempt_ran(world, plan_path, plan)
    flow.train(world["config"], plan_id, run=lambda step_dir, **kw: AttemptResult(attempt, "99", 0, None, "ok"))
    (Path(plan["run_dir"]) / "weights" / "best.pt").write_bytes(b"swapped")
    assert flow.register(world["config"], plan_id, publish=_publish_to_copy(world)) == flow.EXIT_REFUSED
    assert not (plan_path.parent / "register.done.json").exists()


def test_register_refuses_inside_an_lsf_job(world: dict, monkeypatch) -> None:
    monkeypatch.setenv("LSB_JOBID", "1")
    plan_id, _plan_path, _plan = _written(world)
    assert flow.register(world["config"], plan_id) == 2


def test_snakefile_outputs_are_runner_sentinels_only_and_rules_are_local() -> None:
    text = "\n".join(
        line for line in (REPO_ROOT / "workflows" / "training.smk").read_text().splitlines()
        if not line.lstrip().startswith("#")
    ) + "\n"
    assert "directory(" not in text
    outputs = re.findall(r"output:\s*\n\s*(.+?),\n", text)
    assert outputs and all(o.startswith('TRAINING + "/{plan}/') and o.endswith('.done.json"') for o in outputs)
    rules = set(re.findall(r"^rule (\w+):", text, re.M))
    local = set(re.search(r"^localrules: (.+)$", text, re.M).group(1).replace(" ", "").split(","))
    assert rules <= local
