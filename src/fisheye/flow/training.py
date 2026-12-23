"""Cluster (LSF) training: plan on ws1, train in the pinned image, register on ws1.

Design: docs/design/2026-11-17-cluster-training/review_and_design.md. Detect is
the first task adapter; pose and subject masks follow the same contract.

``plan`` (ws1, operator): validates a training request and writes an immutable
plan under ``<flow_root>/training/<plan_id>/``. ``plan_id`` is the sha256 of
the plan's canonical JSON. The plan pins:

- the image: ``.sif`` path and sha256 (re-hashed now), OCI digest, and the
  commit and env lock read from the image's own ``/opt/palette/IDENTITY.json``;
- every input by content: a frozen copy of the training config (base weights
  and dataset paths made absolute, recipe overrides applied and listed), the
  manifest, the base weights, and each training zarr
  (``palette.tree_sha256.path_size_content.v1``);
- the run id and a fresh output directory, which must not exist yet.

``node`` (inside the image, in the LSF job): refuses unless the image identity,
the image sha256 the job verified, and every input digest still match the
plan; trains with registry writes disabled; writes a receipt LAST, binding the
outputs (sha256 of best.pt, last.pt, results.csv) and best.pt's own metrics to
the plan.

``train`` (ws1, Snakemake local rule): submits ``node`` through
:func:`fisheye.flow.lsf.run_attempt` with the plan's image and the config's
GPU resources; writes ``train.done.json`` only from a receipt that verifies.

``register`` (ws1, writer host): re-verifies the receipt against the files on
disk and records the run through ``publish_registry_shadow`` with status
``awaiting_promotion``, which model resolution never selects. Promotion is an
explicit, separate step.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

from fisheye.flow.config import FlowConfigError, LsfSettings, parse_lsf_settings
from fisheye.flow.lsf import (
    ATTEMPT_PLACEHOLDER,
    IMAGE_SHA256_FILE,
    ContainerSpec,
    latest_attempt_dir,
    read_exit,
    write_json_atomic,
)

CONFIG_SCHEMA = "palette.flow.training_config.v1"
REQUEST_SCHEMA = "palette.flow.training_request.v1"
PLAN_SCHEMA = "palette.flow.training_plan.v1"
RECEIPT_SCHEMA = "palette.flow.training_receipt.v1"
SENTINEL_SCHEMA = "palette.flow.training_step.v1"
IMAGE_IDENTITY_SCHEMA = "palette.image_identity.v1"
TREE_DIGEST = "palette.tree_sha256.path_size_content.v1"
REGISTERED_STATUS = "awaiting_promotion"
TASKS = frozenset({"detect"})
# Scientific recipe keys a request may override; each override is recorded.
OVERRIDABLE_TRAINING_PARAMS = frozenset({"batch", "epochs", "patience", "num_workers"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_OCI_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
EXIT_REFUSED = 65


class TrainingPlanError(ValueError):
    """A request, plan or receipt does not satisfy the contract; nothing ran."""


# --- config ------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingFlowConfig:
    flow_root: Path
    registry: Path
    backup_dir: Path
    ops_deployment: Path
    models_root: Path
    durable_root: Path
    lsf: LsfSettings

    @property
    def training_root(self) -> Path:
        return self.flow_root / "training"

    @property
    def lsf_state_dir(self) -> Path:
        return self.flow_root / "lsf"

    def plan_dir(self, plan_id: str) -> Path:
        if not _SHA256.fullmatch(plan_id):
            raise TrainingPlanError(f"plan id must be 64 hex characters: {plan_id!r}")
        return self.training_root / plan_id


def _abs(raw: Mapping[str, Any], key: str) -> Path:
    value = raw.get(key)
    if not isinstance(value, str) or not value.startswith("/"):
        raise FlowConfigError(f"training config needs {key!r} as an absolute path")
    return Path(value)


def parse_training_config(raw: Mapping[str, Any]) -> TrainingFlowConfig:
    if raw.get("schema") != CONFIG_SCHEMA:
        raise FlowConfigError(f"config schema must be {CONFIG_SCHEMA!r}")
    config = TrainingFlowConfig(
        flow_root=_abs(raw, "flow_root"),
        registry=_abs(raw, "registry"),
        backup_dir=_abs(raw, "backup_dir"),
        ops_deployment=_abs(raw, "ops_deployment"),
        models_root=_abs(raw, "models_root"),
        durable_root=_abs(raw, "durable_root"),
        lsf=parse_lsf_settings(raw.get("lsf")),
    )
    for name in ("flow_root", "models_root"):
        if not getattr(config, name).is_relative_to(config.durable_root):
            # The compute node reads plans and writes runs only under the bind.
            raise FlowConfigError(f"{name} must be under durable_root {config.durable_root}")
    if not config.lsf.gpu:
        raise FlowConfigError("training needs lsf.gpu (for example 'num=1')")
    if config.lsf.backend != "bsub":
        # The training job runs inside the pinned image, and csub has no Apptainer.
        raise FlowConfigError("training runs on lsf.backend 'bsub' only")
    return config


def load_training_config(path: str | Path) -> TrainingFlowConfig:
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise FlowConfigError(f"unreadable training config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise FlowConfigError("training config must be a JSON object")
    return parse_training_config(raw)


# --- digests -----------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_digest(path: Path) -> dict[str, Any]:
    from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID, inventory_tree

    assert TREE_DIGEST_SCHEMA_ID == TREE_DIGEST
    inventory = inventory_tree(Path(path))
    return {"digest_schema_id": TREE_DIGEST, "tree_sha256": inventory.tree_sha256,
            "file_count": inventory.file_count, "byte_count": inventory.apparent_bytes}


def canonical_json(document: Mapping[str, Any]) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- image identity ----------------------------------------------------------


def read_sif_identity(sif_path: Path) -> dict[str, Any]:
    """``/opt/palette/IDENTITY.json`` from the image itself (ws1 has apptainer)."""

    import subprocess

    completed = subprocess.run(
        ["apptainer", "exec", "--cleanenv", "--no-home", str(sif_path), "cat", "/opt/palette/IDENTITY.json"],
        capture_output=True, text=True, timeout=300,
    )
    if completed.returncode != 0:
        raise TrainingPlanError(f"could not read IDENTITY.json from {sif_path}: {completed.stderr.strip()[-300:]}")
    return json.loads(completed.stdout)


def _check_identity(identity: Mapping[str, Any], image: Mapping[str, Any]) -> None:
    if identity.get("schema") != IMAGE_IDENTITY_SCHEMA:
        raise TrainingPlanError(f"image identity schema is {identity.get('schema')!r}")
    for key in ("palette_commit", "env_lock_sha256"):
        if identity.get(key) != image[key]:
            raise TrainingPlanError(
                f"image {key} {identity.get(key)!r} differs from the planned {image[key]!r}"
            )


# --- plan --------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrainingPlanError(message)


def _durable_file(path: Any, durable_root: Path, what: str) -> Path:
    _require(isinstance(path, str) and path.startswith("/"), f"{what} must be an absolute path")
    resolved = Path(path)
    _require(resolved.is_relative_to(durable_root), f"{what} must be under {durable_root}: {path}")
    _require(resolved.exists(), f"{what} does not exist: {path}")
    return resolved


def _registry_state(registry: Path, *, set_id: str, run_id: str) -> None:
    import sqlite3

    con = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
    try:
        _require(
            con.execute("SELECT 1 FROM training_sets WHERE set_id = ?", (set_id,)).fetchone() is not None,
            f"training set {set_id!r} is not registered",
        )
        _require(
            con.execute("SELECT 1 FROM training_runs WHERE run_id = ?", (run_id,)).fetchone() is None,
            f"training run {run_id!r} already exists in the registry",
        )
    finally:
        con.close()


def build_plan(
    config: TrainingFlowConfig,
    request: Mapping[str, Any],
    *,
    identity_reader: Callable[[Path], Mapping[str, Any]] = read_sif_identity,
    now: Optional[str] = None,
) -> tuple[dict[str, Any], str]:
    """Validate ``request``; return the plan and the frozen training config YAML."""

    import yaml

    from fisheye.training.config import DetectConfig

    _require(request.get("schema") == REQUEST_SCHEMA, f"request schema must be {REQUEST_SCHEMA!r}")
    task = request.get("task")
    _require(task in TASKS, f"task must be one of {sorted(TASKS)}")
    run_name = request.get("run_name")
    _require(isinstance(run_name, str) and bool(_RUN_NAME.fullmatch(run_name)),
             "run_name must be a plain name of letters, digits, '_', '.', '-'")
    durable = config.durable_root

    image = dict(request.get("image") or {})
    sif = _durable_file(image.get("sif_path"), durable, "image.sif_path")
    _require(_SHA256.fullmatch(str(image.get("sif_sha256", ""))) is not None, "image.sif_sha256 must be 64 hex")
    _require(_OCI_DIGEST.fullmatch(str(image.get("image_digest", ""))) is not None,
             "image.image_digest must be sha256:<64 hex>")
    _require(_COMMIT.fullmatch(str(image.get("palette_commit", ""))) is not None,
             "image.palette_commit must be a full 40-hex commit")
    _require(_SHA256.fullmatch(str(image.get("env_lock_sha256", ""))) is not None,
             "image.env_lock_sha256 must be 64 hex")
    actual_sif = sha256_file(sif)
    _require(actual_sif == image["sif_sha256"], f"image sha256 is {actual_sif}, request says {image['sif_sha256']}")
    identity = dict(identity_reader(sif))
    _check_identity(identity, image)

    config_path = _durable_file(request.get("config_path"), durable, "config_path")
    manifest_path = _durable_file(request.get("manifest_path"), durable, "manifest_path")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    set_id = request.get("set_id") or manifest.get("set_id")
    _require(isinstance(set_id, str) and bool(set_id), "set_id is required (request or manifest)")
    _require(manifest.get("set_id") in (None, set_id), f"manifest set_id {manifest.get('set_id')!r} != {set_id!r}")

    weights = dict(request.get("base_weights") or {})
    weights_path = _durable_file(weights.get("path"), durable, "base_weights.path")
    _require(_SHA256.fullmatch(str(weights.get("sha256", ""))) is not None, "base_weights.sha256 must be 64 hex")
    actual_weights = sha256_file(weights_path)
    _require(actual_weights == weights["sha256"],
             f"base weights sha256 is {actual_weights}, request says {weights['sha256']}")

    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    _require(isinstance(raw_config, dict) and raw_config.get("task") == task, f"config task must be {task!r}")
    overrides = dict(request.get("recipe_overrides") or {})
    unknown = sorted(set(overrides) - OVERRIDABLE_TRAINING_PARAMS)
    _require(not unknown, f"recipe_overrides may only set {sorted(OVERRIDABLE_TRAINING_PARAMS)}; got {unknown}")
    _require(not overrides or bool(str(request.get("override_reason") or "").strip()),
             "recipe_overrides need an override_reason")
    dataset_paths = dict(request.get("dataset_paths") or {})
    configured = raw_config.get("datasets") or {}
    _require(set(dataset_paths) <= set(configured), f"dataset_paths names unknown datasets {sorted(set(dataset_paths) - set(configured))}")

    datasets: dict[str, dict[str, Any]] = {}
    frozen = json.loads(json.dumps(raw_config))  # deep copy, YAML-safe values only
    for name, entry in configured.items():
        recorded = str(entry.get("zarr_path"))
        current = dataset_paths.get(name, recorded)
        zarr_path = _durable_file(current, durable, f"dataset {name!r} zarr_path")
        datasets[name] = {"recorded_path": recorded, "path": str(zarr_path), **tree_digest(zarr_path)}
        frozen["datasets"][name]["zarr_path"] = str(zarr_path)

    run_id = f"{run_name}_{task}_{(now or _utc_now())[:10].replace('-', '')}"
    run_parent = config.models_root / task / set_id
    run_dir = run_parent / run_id
    _require(not run_dir.exists(), f"output directory already exists: {run_dir}")
    _registry_state(config.registry, set_id=set_id, run_id=run_id)

    params = frozen.setdefault("training_params", {})
    recipe_before = {key: params.get(key) for key in overrides}
    params.update(overrides)
    params["model"] = str(weights_path)
    params["project"] = str(run_parent)
    frozen_yaml = yaml.safe_dump(frozen, sort_keys=False)
    # Validate the frozen config exactly as the trainer will load it.
    DetectConfig(**yaml.safe_load(frozen_yaml))

    plan = {
        "schema": PLAN_SCHEMA,
        "created_utc": now or _utc_now(),
        "task": task,
        "run_id": run_id,
        "set_id": set_id,
        "run_dir": str(run_dir),
        "image": {**image, "identity": identity},
        "inputs": {
            "config": {"source_path": str(config_path), "source_sha256": sha256_file(config_path)},
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "base_weights": {"path": str(weights_path), "sha256": actual_weights},
            "datasets": datasets,
        },
        "recipe_overrides": {"values": overrides, "previous": recipe_before,
                             "reason": request.get("override_reason")} if overrides else None,
        "resources": {"queue": config.lsf.queue, "gpu": config.lsf.gpu, "ncores": config.lsf.ncores,
                      "mem_gb": config.lsf.mem_gb, "walltime": config.lsf.walltime},
        "request": dict(request),
    }
    return plan, frozen_yaml


def write_plan(config: TrainingFlowConfig, plan: Mapping[str, Any], frozen_yaml: str) -> tuple[str, Path]:
    """Write the plan directory; ``plan.json`` last. Refuses an existing plan.

    ``plan_id`` names the plan: the sha256 of the validated plan content. The
    integrity anchor every later step checks is the sha256 of the written
    ``plan.json`` bytes, which also bind the frozen config's final path and
    digest (its train/val placeholders live in the plan directory).
    """

    plan_id = hashlib.sha256(canonical_json(plan)).hexdigest()
    plan_dir = config.plan_dir(plan_id)
    plan_dir.mkdir(parents=True, exist_ok=False)
    inputs_dir = plan_dir / "inputs"
    inputs_dir.mkdir()
    for name in ("dummy_train.txt", "dummy_val.txt"):
        (inputs_dir / name).write_text("")
    frozen_path = inputs_dir / "training_config.frozen.yaml"
    # Ultralytics resolves train/val; point them at the plan's own placeholders.
    import yaml

    frozen = yaml.safe_load(frozen_yaml)
    frozen["train"] = str(inputs_dir / "dummy_train.txt")
    frozen["val"] = str(inputs_dir / "dummy_val.txt")
    text = yaml.safe_dump(frozen, sort_keys=False)
    frozen_path.write_text(text, encoding="utf-8")
    document = json.loads(json.dumps(plan))
    document["plan_id"] = plan_id
    document["inputs"]["config"]["frozen_path"] = str(frozen_path)
    document["inputs"]["config"]["frozen_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    write_json_atomic(plan_dir / "plan.json", document)
    return plan_id, plan_dir / "plan.json"


def load_plan(path: Path) -> dict[str, Any]:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(plan.get("schema") == PLAN_SCHEMA, f"not a training plan: {path}")
    return plan


# --- node --------------------------------------------------------------------


def verify_inputs(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Re-hash every planned input; raise on the first mismatch."""

    inputs = plan["inputs"]
    checks: list[dict[str, Any]] = []
    for role, path, expected in (
        ("config", inputs["config"]["frozen_path"], inputs["config"]["frozen_sha256"]),
        ("manifest", inputs["manifest"]["path"], inputs["manifest"]["sha256"]),
        ("base_weights", inputs["base_weights"]["path"], inputs["base_weights"]["sha256"]),
    ):
        actual = sha256_file(Path(path))
        _require(actual == expected, f"{role} {path} changed since planning ({actual} != {expected})")
        checks.append({"role": role, "path": path, "sha256": actual})
    for name, dataset in inputs["datasets"].items():
        actual = tree_digest(Path(dataset["path"]))
        _require(actual["tree_sha256"] == dataset["tree_sha256"],
                 f"dataset {name!r} {dataset['path']} changed since planning")
        checks.append({"role": "dataset", "name": name, "path": dataset["path"], **actual})
    return checks


def _trainer_args(plan: Mapping[str, Any]) -> SimpleNamespace:
    inputs = plan["inputs"]
    return SimpleNamespace(
        config_path=inputs["config"]["frozen_path"], run_name=plan["run_id"],
        project=str(Path(plan["run_dir"]).parent), manifest=inputs["manifest"]["path"],
        set_id=plan["set_id"], allow_source_mismatch=False, profile=False, registry=None,
        log_registry=False, export_onnx=False, export_trt=False, onnx_opset=11, onnx_simplify=False,
        onnx_path=None, nms_conf=0.3, nms_iou=0.65, nms_topk=1, trt_precision="fp16", trtexec=None,
        trt_cuda_graph=False, trt_profiling=False, trt_verbose=False,
    )


def _run_trainer_quietly(trainer: Callable[[Any], int], args: Any, log_path: Path) -> int:
    """Run the trainer with fd 1 and 2 on a log file; stdout stays the receipt's."""

    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    with log_path.open("a", buffering=1, encoding="utf-8", errors="replace") as log:
        # Both levels: fds for C extensions and worker processes, the Python
        # streams for code (and test harnesses) that replaced sys.stdout.
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                return int(trainer(args) or 0)
        finally:
            log.flush()
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out)
            os.close(saved_err)


def _software_versions() -> dict[str, Optional[str]]:
    versions: dict[str, Optional[str]] = {"python": sys.version.split()[0]}
    for module in ("torch", "ultralytics", "numpy", "zarr", "numcodecs"):
        try:
            versions[module] = str(__import__(module).__version__)
        except Exception:  # noqa: BLE001 - absence is recorded, not fatal
            versions[module] = None
    try:
        import torch

        versions["torch_cuda"] = torch.version.cuda
        versions["cudnn"] = str(torch.backends.cudnn.version())
    except Exception:  # noqa: BLE001
        pass
    return versions


def _peak_gpu_memory() -> Optional[dict[str, int]]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return {"max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated())}
    except Exception:  # noqa: BLE001
        return None


def collect_outputs(plan: Mapping[str, Any]) -> dict[str, Any]:
    import pandas as pd

    from fisheye.training.training_run_shared import (
        ULTRALYTICS_BOX_METRIC_COLUMNS,
        best_checkpoint_validation_metrics,
    )

    run_dir = Path(plan["run_dir"])
    files = {}
    for key, relative in (("best_pt", "weights/best.pt"), ("last_pt", "weights/last.pt"),
                          ("results_csv", "results.csv")):
        path = run_dir / relative
        _require(path.is_file(), f"training output missing: {path}")
        files[key] = {"path": str(path), "sha256": sha256_file(path)}
    results = pd.read_csv(run_dir / "results.csv")
    results.columns = results.columns.str.strip()
    metrics = best_checkpoint_validation_metrics(
        weights_path=run_dir / "weights" / "best.pt", results_df=results,
        columns=ULTRALYTICS_BOX_METRIC_COLUMNS,
    )
    return {"run_dir": str(run_dir), "files": files, "metrics": metrics}


@contextlib.contextmanager
def _registry_writes_disabled(name: str):
    """Disable registry writes for the trainer only, then restore the caller's value.

    The trainer runs in this process, so the variable must not outlive it: a
    leaked value silently disables registry writes for whatever runs next in
    the same process (seen in CI as later registry tests finding no row).
    """

    previous = os.environ.get(name)
    os.environ[name] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def node(
    plan_path: Path,
    attempt_dir: Path,
    *,
    environ: Mapping[str, str] = os.environ,
    trainer: Optional[Callable[[Any], int]] = None,
    identity_loader: Optional[Callable[[], Optional[Mapping[str, Any]]]] = None,
) -> tuple[int, dict[str, Any]]:
    """Verify, train, and return (exit code, receipt). The receipt is written last."""

    from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
    from fisheye.shared.system_metadata import get_gpu_info, load_image_identity

    started = _utc_now()
    plan_bytes = Path(plan_path).read_bytes()
    plan = load_plan(Path(plan_path))
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA, "plan_id": plan.get("plan_id"),
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(), "run_id": plan["run_id"],
        "started_utc": started, "status": "refused",
    }
    try:
        identity = dict((identity_loader or load_image_identity)() or {})
        _check_identity(identity, plan["image"])
        verified_sif = environ.get("PALETTE_IMAGE_SHA256")
        _require(verified_sif == plan["image"]["sif_sha256"],
                 f"job verified image sha256 {verified_sif!r}, plan pins {plan['image']['sif_sha256']}")
        receipt["image"] = {"identity": identity, "sif_sha256_verified_on_node": verified_sif}
        receipt["inputs_verified"] = verify_inputs(plan)
        _require(not Path(plan["run_dir"]).exists(), f"output directory already exists: {plan['run_dir']}")
    except TrainingPlanError as exc:
        receipt.update({"error": str(exc), "ended_utc": _utc_now()})
        write_json_atomic(Path(attempt_dir) / "receipt.json", receipt)
        return EXIT_REFUSED, receipt

    if trainer is None:
        from fisheye.training.train_detection import main as trainer
    receipt["execution"] = {
        "lsf": {key: environ.get(key) for key in ("LSB_JOBID", "LSB_QUEUE", "LSB_HOSTS", "LSB_MCPU_HOSTS")},
        "hostname": os.uname().nodename,
        "accelerator": get_gpu_info(),
    }
    receipt["software"] = _software_versions()
    began = time.time()
    try:
        with _registry_writes_disabled(REGISTRY_WRITES_DISABLED_ENV):
            exit_code = _run_trainer_quietly(trainer, _trainer_args(plan), Path(attempt_dir) / "trainer.log")
    except BaseException as exc:  # noqa: BLE001 - a crashed trainer is a failed run
        exit_code = 1
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    receipt["execution"]["train_seconds"] = round(time.time() - began, 1)
    receipt["execution"]["peak_gpu_memory"] = _peak_gpu_memory()
    if exit_code == 0:
        try:
            receipt["outputs"] = collect_outputs(plan)
            receipt["status"] = "success"
        except (TrainingPlanError, FileNotFoundError, ValueError) as exc:
            exit_code = 1
            receipt["error"] = f"outputs: {exc}"
    if exit_code != 0:
        receipt["status"] = "failed"
    receipt["exit_code"] = exit_code
    receipt["ended_utc"] = _utc_now()
    write_json_atomic(Path(attempt_dir) / "receipt.json", receipt)
    return exit_code, receipt


# --- ws1 steps ---------------------------------------------------------------


def _sentinel(path: Path, **fields: Any) -> None:
    write_json_atomic(path, {"schema": SENTINEL_SCHEMA, "written_utc": _utc_now(), **fields})


def verify_receipt(plan_path: Path, attempt_dir: Path) -> dict[str, Any]:
    """The receipt of a successful attempt, checked against the plan and the files now."""

    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    code, _document = read_exit(attempt_dir)
    _require(code == 0, f"attempt {attempt_dir} exited {code}")
    receipt = json.loads((attempt_dir / "receipt.json").read_text(encoding="utf-8"))
    _require(receipt.get("schema") == RECEIPT_SCHEMA and receipt.get("status") == "success",
             f"receipt is not a successful training receipt: {receipt.get('status')!r}")
    _require(receipt.get("plan_sha256") == hashlib.sha256(plan_bytes).hexdigest(),
             "receipt was written for a different plan")
    node_sha = (attempt_dir / IMAGE_SHA256_FILE).read_text().strip()
    _require(node_sha == plan["image"]["sif_sha256"], "the job's image check does not match the plan")
    _require(receipt["image"]["sif_sha256_verified_on_node"] == node_sha, "receipt image sha256 disagrees")
    _check_identity(receipt["image"]["identity"], plan["image"])
    for key, entry in receipt["outputs"]["files"].items():
        _require(sha256_file(Path(entry["path"])) == entry["sha256"], f"output {key} changed since training")
    return receipt


def container_for(plan: Mapping[str, Any]) -> ContainerSpec:
    image = plan["image"]
    return ContainerSpec(
        sif_path=Path(image["sif_path"]), sif_sha256=image["sif_sha256"],
        env=(("PALETTE_IMAGE_DIGEST", image["image_digest"]),),
    )


def train(config: TrainingFlowConfig, plan_id: str, *, run=None) -> int:
    from fisheye.flow.lsf import run_attempt, scheduler_cache

    plan_dir = config.plan_dir(plan_id)
    plan_path = plan_dir / "plan.json"
    plan = load_plan(plan_path)
    sentinel = plan_dir / "train.done.json"
    if sentinel.exists():
        return 0
    cache = scheduler_cache(config.lsf_state_dir, config.lsf)
    result = (run or run_attempt)(
        plan_dir / "train",
        job_name=f"palette-train-{plan_id[:12]}",
        remote_repo=Path("/opt/palette"),
        argv=["-m", "fisheye.flow.training", "node", "--plan", str(plan_path),
              "--attempt-dir", ATTEMPT_PLACEHOLDER],
        settings=config.lsf,
        cache=cache,
        container=container_for(plan),
    )
    if result.exit_code != 0:
        print(f"training attempt failed ({result.exit_code}): {result.reason}", file=sys.stderr)
        return result.exit_code or 1
    try:
        receipt = verify_receipt(plan_path, result.attempt_dir)
    except (TrainingPlanError, OSError, KeyError, ValueError) as exc:
        print(f"training receipt does not verify: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    _sentinel(sentinel, plan_id=plan_id, step="train", attempt_dir=str(result.attempt_dir),
              receipt_sha256=sha256_file(result.attempt_dir / "receipt.json"), run_id=receipt["run_id"])
    return 0


def registry_record(plan: Mapping[str, Any], receipt: Mapping[str, Any], *, plan_path: Path,
                    receipt_path: Path, registrar: Mapping[str, Any]) -> dict[str, Any]:
    """The ``record_training_run`` arguments for a verified cluster run."""

    files = receipt["outputs"]["files"]
    final_metrics = dict(receipt["outputs"]["metrics"])
    final_metrics.update({"stage": "completed", "status_detail": "cluster_training_awaiting_promotion"})
    invocation = {
        "tool": "fisheye.flow.training",
        "cluster_training": {
            "plan_id": plan["plan_id"],
            "plan_path": str(plan_path),
            "plan_sha256": sha256_file(plan_path),
            "receipt_path": str(receipt_path),
            "receipt_sha256": sha256_file(receipt_path),
            "image": plan["image"],
            "inputs": plan["inputs"],
            "recipe_overrides": plan.get("recipe_overrides"),
            "resources": plan["resources"],
            "execution": receipt.get("execution"),
            "software": receipt.get("software"),
            "registrar": dict(registrar),
        },
    }
    return {
        "run_id": plan["run_id"], "set_id": plan["set_id"], "task_type": plan["task"],
        "config_path": Path(plan["inputs"]["config"]["frozen_path"]),
        "manifest_path": Path(plan["inputs"]["manifest"]["path"]),
        "model_path": Path(files["best_pt"]["path"]), "metrics_path": Path(files["results_csv"]["path"]),
        "config_sha256": plan["inputs"]["config"]["frozen_sha256"],
        "manifest_sha256": plan["inputs"]["manifest"]["sha256"],
        "model_sha256": files["best_pt"]["sha256"], "metrics_sha256": files["results_csv"]["sha256"],
        "status": REGISTERED_STATUS, "final_metrics": final_metrics, "invocation": invocation,
    }


def register(config: TrainingFlowConfig, plan_id: str, *, publish=None) -> int:
    from fisheye.registry.write_policy import running_inside_lsf_job

    if running_inside_lsf_job():
        print("refusing to register from inside an LSF job", file=sys.stderr)
        return 2
    plan_dir = config.plan_dir(plan_id)
    sentinel = plan_dir / "register.done.json"
    if sentinel.exists():
        return 0
    train_done = json.loads((plan_dir / "train.done.json").read_text())
    plan_path = plan_dir / "plan.json"
    plan = load_plan(plan_path)
    attempt_dir = Path(train_done["attempt_dir"])
    try:
        receipt = verify_receipt(plan_path, attempt_dir)
        _registry_state(config.registry, set_id=plan["set_id"], run_id=plan["run_id"])
    except (TrainingPlanError, OSError, KeyError, ValueError) as exc:
        print(f"refusing to register: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    from fisheye.registry.shadow_publish import publish_registry_shadow
    from fisheye.shared.system_metadata import get_git_info

    record = registry_record(plan, receipt, plan_path=plan_path, receipt_path=attempt_dir / "receipt.json",
                             registrar={"code": get_git_info(), "registered_utc": _utc_now()})

    def mutate(candidate: Path) -> dict[str, Any]:
        from fisheye.registry.db import Registry

        registry = Registry(candidate)
        try:
            registry.record_training_run(**record)
        finally:
            registry.close()
        return {"operation": "register_cluster_training_run", "run_id": plan["run_id"],
                "status": REGISTERED_STATUS}

    backup = config.backup_dir / f"palette_registry.before_cluster_training_{plan['run_id']}.sqlite"
    publication = (publish or publish_registry_shadow)(
        canonical_registry=config.registry, backup_path=backup, mutate=mutate,
    )
    to_json = getattr(publication, "to_json", None)
    _sentinel(sentinel, plan_id=plan_id, step="register", run_id=plan["run_id"],
              status=REGISTERED_STATUS, publication=to_json() if callable(to_json) else None)
    return 0


def status(config: TrainingFlowConfig) -> dict[str, Any]:
    plans = []
    for plan_path in sorted(config.training_root.glob("*/plan.json")):
        plan_dir = plan_path.parent
        attempt = latest_attempt_dir(plan_dir / "train")
        code, _ = read_exit(attempt) if attempt else (None, None)
        plans.append({
            "plan_id": plan_dir.name,
            "run_id": json.loads(plan_path.read_text()).get("run_id"),
            "latest_attempt": str(attempt) if attempt else None,
            "latest_exit_code": code,
            "trained": (plan_dir / "train.done.json").exists(),
            "registered": (plan_dir / "register.done.json").exists(),
        })
    return {"schema": "palette.flow.training_status.v1", "plans": plans}


# --- CLI ---------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fisheye.flow.training", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan", help="ws1: validate a request and write an immutable plan")
    p_plan.add_argument("--config", required=True)
    p_plan.add_argument("--request", required=True)
    p_node = sub.add_parser("node", help="inside the image on the compute node")
    p_node.add_argument("--plan", required=True)
    p_node.add_argument("--attempt-dir", required=True)
    for name in ("train", "register"):
        p = sub.add_parser(name)
        p.add_argument("plan_id")
        p.add_argument("--config", required=True)
    p_status = sub.add_parser("status")
    p_status.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    if args.command == "node":
        code, receipt = node(Path(args.plan), Path(args.attempt_dir))
        print(json.dumps(receipt, sort_keys=True, default=str))
        return code
    try:
        config = load_training_config(args.config)
    except FlowConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.command == "plan":
        try:
            request = json.loads(Path(args.request).read_text(encoding="utf-8"))
            plan, frozen_yaml = build_plan(config, request)
            plan_id, plan_path = write_plan(config, plan, frozen_yaml)
        except (TrainingPlanError, OSError, ValueError) as exc:
            print(f"plan refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        print(json.dumps({"plan_id": plan_id, "plan_path": str(plan_path), "run_id": plan["run_id"]}))
        return 0
    if args.command == "train":
        return train(config, args.plan_id)
    if args.command == "register":
        return register(config, args.plan_id)
    print(json.dumps(status(config), indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "CONFIG_SCHEMA",
    "PLAN_SCHEMA",
    "RECEIPT_SCHEMA",
    "REGISTERED_STATUS",
    "REQUEST_SCHEMA",
    "TrainingFlowConfig",
    "TrainingPlanError",
    "build_plan",
    "load_training_config",
    "node",
    "parse_training_config",
    "register",
    "registry_record",
    "status",
    "train",
    "verify_inputs",
    "verify_receipt",
    "write_plan",
]
