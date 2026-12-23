"""One generic per-recording chain for ``workflows/chain.smk``.

``python -m fisheye.flow.chain <plan|step|status|controller> --config CAMPAIGN.json``
``python -m fisheye.flow.chain node-run -- <argv...>``   (compute node only)

Design: docs/design/2026-10-07-workflow-runner/addendum_2026-12-20_generic_recording_chain.md.

A chain is a list of steps. Each step is an existing Palette command, the
steps it needs first, and the Palette validator that decides whether it is
done. Three files describe one campaign:

- the **chain definition** (in the repository, ``workflows/chains/<chain_id>.json``):
  the steps, their commands, validators and gates;
- the **campaign config** (operator): deployments, job cap, and the LSF
  settings and attempt cap of each step. It cannot change a command, a
  validator, a gate or the order of steps;
- one **sealed task** per recording (``<tasks_dir>/<recording_id>.json``):
  every path, run name and parameter, frozen before Snakemake loads.

Commands:

- ``plan`` (ws1): which step sentinels this run can drive, and which recordings
  are awaiting a gate (for example a review a person has not accepted yet).
- ``step <recording> <name>`` (ws1, one Snakemake local rule): the ordered
  checks of the addendum; at most one LSF attempt; the sentinel only after the
  step's validator passes on ws1.
- ``node-run`` (compute node): the payload of every attempt. It gives the
  command job-local scratch and keeps the registry out of reach.
- ``status`` (ws1): NFS evidence only; never contacts a login node.

Exit codes: 0 done (sentinel written), 65 refused (deterministic: fix the task,
the config, the deployment or the destination), 1 failed (rerun the controller
to retry, up to the step's attempt cap).

This version runs ``lsf`` steps only. ``local`` steps and registry-writer steps
are described in the addendum and refused here until a chain needs them.

A step's command runs under Palette's own interpreter unless the step declares
an ``environment``: another Python environment, named and pinned in the sealed
task, for a model whose dependencies Palette's environment cannot hold. Such a
step imports no Palette code. The job is still ``node-run`` at the pinned
Palette commit; only the child process uses the other interpreter. One kind
exists, ``pinned_env_dir`` (an environment folder with an identity file whose
SHA-256 is sealed). A container image pinned by its own SHA-256 is a second
kind, refused here until a chain needs it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from fisheye.flow import probes
from fisheye.flow.config import (
    FlowConfigError,
    LsfSettings,
    _int,
    _path,
    _reject_v1_state,
    parse_lsf_settings,
)
from fisheye.flow.intake import EXIT_DONE, EXIT_FAILED, EXIT_REFUSED, Exec, _exec, _git_head
from fisheye.flow.lsf import (
    ATTEMPT_PLACEHOLDER,
    BjobsCache,
    _revalidate,
    attachable,
    latest_attempt_dir,
    read_exit,
    run_attempt,
    scheduler_cache,
    settle_unknown_submission,
    unfinished_reason,
    write_json_atomic,
)
from fisheye.flow.probes import GATE_EVIDENCE_KEY, ProbeNotSatisfied
from fisheye.flow.provider_behavior import node_scratch_base
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV

WORKFLOW = "chain"
DEFINITION_SCHEMA = "palette.flow.chain_definition.v1"
CONFIG_SCHEMA = "palette.flow.chain_config.v1"
TASK_SCHEMA = "palette.flow.chain_task.v1"
PLAN_SCHEMA = "palette.flow.chain_plan.v1"
SENTINEL_SCHEMA = "palette.flow_chain_step.v1"
DEFAULT_MAX_CONCURRENT_LSF_JOBS = 4
DEFAULT_MAX_ATTEMPTS = 2
# A file a node just published can look missing from ws1 for a while.
DESTINATION_VISIBILITY_TIMEOUT_S = 120
DESTINATION_VISIBILITY_POLL_S = 5
REGISTRY_GUARD_NAME = "registry_must_not_be_opened.sqlite"
NODE_SCRATCH_PLACEHOLDER = "{node_scratch}"

_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_KEY = re.compile(r"[a-z][a-z0-9_]*")
_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
_SHA256 = re.compile(r"[0-9a-f]{64}")

_DEFINITION_KEYS = frozenset({"schema", "chain_id", "task_keys", "steps"})
_STEP_KEYS = frozenset({
    "name", "needs", "where", "destination", "argv", "validator", "gate", "environment",
})
ENVIRONMENT_KIND_PINNED_ENV_DIR = "pinned_env_dir"
_ENVIRONMENT_KEYS = frozenset({"kind", "python", "identity_file", "identity_sha256", "pythonpath"})
# Never passed from the job to a step's own interpreter: they point Python, or
# the loader of its compiled extensions, at Palette's environment or at the
# user's. The job starts through scripts/py, which puts Palette's environment
# first on PYTHONPATH and on LD_LIBRARY_PATH; a model's own torch and NumPy
# must not load Palette's libstdc++, OpenMP or CUDA libraries.
_FOREIGN_ENV_DROPPED = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE",
                        "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
                        "XDG_CONFIG_HOME", "XDG_DATA_HOME",
                        "LD_LIBRARY_PATH", "LD_PRELOAD")
_PROBE_KEYS = frozenset({"name", "task_keys"})
_CONFIG_KEYS = frozenset({
    "schema", "chain_id", "campaign_id", "flow_root", "tasks_dir", "ops_deployment",
    "lsf_repo", "lsf", "steps", "recordings", "max_concurrent_lsf_jobs",
})
# Shared by every step: where jobs are submitted and how the runner waits.
_SHARED_LSF_KEYS = frozenset({
    "submit_host", "max_wait_s", "poll_s", "heartbeat_stale_s", "bjobs_min_interval_s",
    # How jobs reach LSF: "bsub" (the default) or "csub" with its own settings.
    "backend", "csub",
})
# What an operator tunes per step.
_STEP_LSF_KEYS = frozenset({"queue", "ncores", "mem_gb", "walltime", "gpu", "max_wait_s"})
_STEP_SETTING_KEYS = frozenset({"lsf", "max_attempts"})
_TASK_KEYS = frozenset({"schema", "chain_id", "recording_id", "values", "task_sha256"})


class PlanRefused(ValueError):
    """The campaign names work that cannot be driven; nothing was submitted."""


# --------------------------------------------------------------------------
# chain definition (reviewed, in the repository)


@dataclass(frozen=True)
class ProbeRef:
    name: str
    task_keys: tuple[str, ...]


@dataclass(frozen=True)
class StepEnvironment:
    """The task keys that name a step's own Python environment."""

    kind: str
    python: str
    identity_file: str
    identity_sha256: str
    pythonpath: tuple[str, ...]


@dataclass(frozen=True)
class ResolvedEnvironment:
    """A step's environment with the sealed task's values filled in."""

    kind: str
    python: Path
    identity_file: Path
    identity_sha256: str
    pythonpath: tuple[Path, ...]

    def record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "python": str(self.python),
            "identity_file": str(self.identity_file),
            "identity_sha256": self.identity_sha256,
            "pythonpath": [str(path) for path in self.pythonpath],
        }


@dataclass(frozen=True)
class Step:
    name: str
    needs: tuple[str, ...]
    destination: str
    argv: tuple[str, ...]
    validator: ProbeRef
    gate: ProbeRef | None
    environment: StepEnvironment | None = None


@dataclass(frozen=True)
class ChainDefinition:
    chain_id: str
    task_keys: tuple[str, ...]
    steps: tuple[Step, ...]
    sha256: str

    def step(self, name: str) -> Step | None:
        return next((step for step in self.steps if step.name == name), None)


def _canonical_sha256(document: Any) -> str:
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _only_keys(raw: Mapping[str, Any], allowed: frozenset[str], *, label: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise FlowConfigError(f"{label} has unknown keys: {unknown}")


def _safe_name(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value):
        raise FlowConfigError(f"{label} must match {_SAFE_NAME.pattern}: {value!r}")
    return value


def _names(value: Any, *, label: str, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and pattern.fullmatch(item) for item in value
    ):
        raise FlowConfigError(f"{label} must be a list of names matching {pattern.pattern}")
    if len(set(value)) != len(value):
        raise FlowConfigError(f"{label} names an entry twice")
    return tuple(value)


def _probe_ref(
    raw: Any, *, label: str, registry: Mapping[str, Any], task_keys: Sequence[str]
) -> ProbeRef:
    if not isinstance(raw, dict):
        raise FlowConfigError(f"{label} must be an object with 'name' and 'task_keys'")
    _only_keys(raw, _PROBE_KEYS, label=label)
    name = raw.get("name")
    if not isinstance(name, str) or name not in registry:
        raise FlowConfigError(
            f"{label} names {name!r}, which is not registered in fisheye.flow.probes"
        )
    keys = _names(raw.get("task_keys"), label=f"{label} task_keys", pattern=_KEY)
    undeclared = sorted(set(keys) - set(task_keys))
    if undeclared:
        raise FlowConfigError(f"{label} reads undeclared task keys: {undeclared}")
    return ProbeRef(name=name, task_keys=keys)


def _checked_argv(raw: Any, *, label: str, task_keys: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw or not all(isinstance(item, str) for item in raw):
        raise FlowConfigError(f"{label} must be a non-empty list of strings")
    for entry in raw:
        for inner in _PLACEHOLDER.findall(entry):
            if inner in ("attempt_dir", "node_scratch"):
                continue
            if inner.startswith("task.") and inner[5:] in task_keys:
                continue
            raise FlowConfigError(
                f"{label} uses '{{{inner}}}'; only {{task.<declared key>}}, "
                "{attempt_dir} and {node_scratch} are filled in"
            )
    return tuple(raw)


def _step_environment(raw: Any, *, label: str, task_keys: Sequence[str]) -> StepEnvironment:
    if not isinstance(raw, dict):
        raise FlowConfigError(f"{label} must be an object")
    _only_keys(raw, _ENVIRONMENT_KEYS, label=label)
    if raw.get("kind") != ENVIRONMENT_KIND_PINNED_ENV_DIR:
        raise FlowConfigError(
            f"{label} 'kind' must be {ENVIRONMENT_KIND_PINNED_ENV_DIR!r}; "
            "no other kind is implemented in this version"
        )
    keys = {name: raw.get(name) for name in ("python", "identity_file", "identity_sha256")}
    pythonpath = raw.get("pythonpath", [])
    if not isinstance(pythonpath, list):
        raise FlowConfigError(f"{label} 'pythonpath' must be a list of task keys")
    for name, key in (*keys.items(), *(("pythonpath", key) for key in pythonpath)):
        if not isinstance(key, str) or key not in task_keys:
            raise FlowConfigError(f"{label} '{name}' must name a declared task key")
    return StepEnvironment(kind=raw["kind"], pythonpath=tuple(pythonpath), **keys)


def resolve_environment(step: Step, values: Mapping[str, str]) -> ResolvedEnvironment | None:
    """Fill a step's environment from the sealed task. Reads no file."""

    declared = step.environment
    if declared is None:
        return None
    return require_environment_shape(
        ResolvedEnvironment(
            kind=declared.kind,
            python=Path(values[declared.python]),
            identity_file=Path(values[declared.identity_file]),
            identity_sha256=values[declared.identity_sha256],
            pythonpath=tuple(Path(values[key]) for key in declared.pythonpath),
        ),
        label=f"step {step.name!r} environment",
    )


def require_environment_shape(environment: ResolvedEnvironment, *, label: str) -> ResolvedEnvironment:
    """Refuse an environment whose values are not well formed. Reads no file."""

    if environment.kind != ENVIRONMENT_KIND_PINNED_ENV_DIR:
        raise FlowConfigError(f"{label}: kind {environment.kind!r} is not implemented")
    named = (("python", environment.python), ("identity_file", environment.identity_file),
             *(("pythonpath", path) for path in environment.pythonpath))
    for name, path in named:
        if not path.is_absolute() or ".." in path.parts or os.pathsep in str(path):
            raise FlowConfigError(f"{label}: '{name}' is not a plain absolute path: {path}")
    if not isinstance(environment.identity_sha256, str) or not _SHA256.fullmatch(
        environment.identity_sha256
    ):
        raise FlowConfigError(f"{label}: 'identity_sha256' is not 64 lowercase hex characters")
    # The identity file describes the folder it is in; an interpreter whose
    # path is outside that folder is not the environment the file identifies.
    # This compares paths as written and does not follow symbolic links.
    if environment.identity_file.parent not in environment.python.parents:
        raise FlowConfigError(
            f"{label}: the interpreter's path is not below the folder that holds "
            "its identity file"
        )
    return environment


def check_environment(environment: ResolvedEnvironment) -> None:
    """Refuse an environment that is not the one the task sealed."""

    try:
        actual = hashlib.sha256(environment.identity_file.read_bytes()).hexdigest()
    except OSError as exc:
        raise FlowConfigError(f"environment identity file cannot be read: {exc}") from exc
    if actual != environment.identity_sha256:
        raise FlowConfigError(
            f"environment identity file {environment.identity_file} has sha256 {actual}; "
            f"the task sealed {environment.identity_sha256}"
        )
    if not environment.python.is_file() or not os.access(environment.python, os.X_OK):
        raise FlowConfigError(f"environment interpreter is not an executable file: "
                              f"{environment.python}")
    for path in environment.pythonpath:
        if not path.is_dir():
            raise FlowConfigError(f"environment pythonpath entry is not a folder: {path}")


def parse_definition(raw: Any) -> ChainDefinition:
    if not isinstance(raw, dict) or raw.get("schema") != DEFINITION_SCHEMA:
        raise FlowConfigError(f"chain definition schema must be {DEFINITION_SCHEMA!r}")
    _only_keys(raw, _DEFINITION_KEYS, label="chain definition")
    chain_id = _safe_name(raw.get("chain_id"), label="chain definition 'chain_id'")
    task_keys = _names(raw.get("task_keys"), label="chain definition 'task_keys'", pattern=_KEY)
    if not task_keys:
        raise FlowConfigError("chain definition declares no task keys")
    if GATE_EVIDENCE_KEY in task_keys:
        raise FlowConfigError(f"task key {GATE_EVIDENCE_KEY!r} is reserved")
    steps_raw = raw.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise FlowConfigError("chain definition needs a non-empty 'steps' list")
    steps: list[Step] = []
    for index, step_raw in enumerate(steps_raw):
        label = f"step {index}"
        if not isinstance(step_raw, dict):
            raise FlowConfigError(f"{label} must be an object")
        if "registry_writer" in step_raw or step_raw.get("where") == "local":
            raise FlowConfigError(
                f"{label}: local and registry-writer steps are not implemented in this version"
            )
        _only_keys(step_raw, _STEP_KEYS, label=label)
        name = _safe_name(step_raw.get("name"), label=f"{label} 'name'")
        label = f"step {name!r}"
        if any(step.name == name for step in steps):
            raise FlowConfigError(f"{label} is defined twice")
        if step_raw.get("where") != "lsf":
            raise FlowConfigError(f"{label} 'where' must be 'lsf'")
        needs = _names(step_raw.get("needs", []), label=f"{label} 'needs'", pattern=_SAFE_NAME)
        earlier = {step.name for step in steps}
        if not set(needs) <= earlier:
            raise FlowConfigError(f"{label} needs a step that is not defined before it")
        destination = step_raw.get("destination")
        if destination not in task_keys:
            raise FlowConfigError(f"{label} 'destination' must be a declared task key")
        if "validator" not in step_raw:
            raise FlowConfigError(f"{label} names no validator; every step needs one")
        steps.append(Step(
            name=name,
            needs=needs,
            destination=destination,
            argv=_checked_argv(step_raw.get("argv"), label=f"{label} 'argv'", task_keys=task_keys),
            validator=_probe_ref(step_raw["validator"], label=f"{label} validator",
                                 registry=probes.VALIDATORS, task_keys=task_keys),
            gate=_probe_ref(step_raw["gate"], label=f"{label} gate",
                            registry=probes.GATES, task_keys=task_keys)
            if step_raw.get("gate") is not None else None,
            environment=_step_environment(step_raw["environment"],
                                          label=f"{label} environment", task_keys=task_keys)
            if "environment" in step_raw else None,
        ))
    return ChainDefinition(chain_id=chain_id, task_keys=task_keys, steps=tuple(steps),
                           sha256=_canonical_sha256(raw))


def definition_path(ops_deployment: Path, chain_id: str) -> Path:
    return ops_deployment / "workflows" / "chains" / f"{chain_id}.json"


# --------------------------------------------------------------------------
# campaign config (operator)


@dataclass(frozen=True)
class StepSettings:
    lsf: LsfSettings
    max_attempts: int


@dataclass(frozen=True)
class ChainFlowConfig:
    flow_root: Path
    campaign_id: str
    tasks_dir: Path
    ops_deployment: Path
    lsf_repo: Path
    definition: ChainDefinition
    steps: Mapping[str, StepSettings]
    recordings: tuple[str, ...] | None = None
    max_concurrent_lsf_jobs: int = DEFAULT_MAX_CONCURRENT_LSF_JOBS

    @property
    def chain_id(self) -> str:
        return self.definition.chain_id

    @property
    def campaign_root(self) -> Path:
        # Under "chains/" so that no chain id can collide with another workflow.
        return self.flow_root / "chains" / self.chain_id / self.campaign_id

    @property
    def lsf_state_dir(self) -> Path:
        return self.flow_root / "lsf"

    @property
    def controller_dir(self) -> Path:
        return self.flow_root / f"controller_{WORKFLOW}" / self.chain_id / self.campaign_id

    @property
    def controller_lock(self) -> Path:
        return self.flow_root / "controller" / f"{WORKFLOW}.{self.chain_id}.{self.campaign_id}.lock"

    def recording_dir(self, recording_id: str) -> Path:
        return self.campaign_root / recording_id

    def task_path(self, recording_id: str) -> Path:
        return self.tasks_dir / f"{recording_id}.json"

    def sentinel_path(self, recording_id: str, step_name: str) -> Path:
        return self.recording_dir(recording_id) / f"{step_name}.done.json"

    def step_dir(self, recording_id: str, step_name: str) -> Path:
        return self.recording_dir(recording_id) / step_name


def _read_json(path: Path, *, label: str) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise FlowConfigError(f"unreadable {label} {path}: {exc}") from exc


def parse_config(
    raw: Any, *, load_definition: Callable[[Path, str], Any] | None = None
) -> ChainFlowConfig:
    if not isinstance(raw, dict) or raw.get("schema") != CONFIG_SCHEMA:
        raise FlowConfigError(f"config schema must be {CONFIG_SCHEMA!r}")
    _only_keys(raw, _CONFIG_KEYS, label="campaign config")
    chain_id = _safe_name(raw.get("chain_id"), label="'chain_id'")
    ops_deployment = _path(raw, "ops_deployment")
    load = load_definition or (
        lambda ops, name: _read_json(definition_path(ops, name), label="chain definition")
    )
    definition = parse_definition(load(ops_deployment, chain_id))
    if definition.chain_id != chain_id:
        raise FlowConfigError(
            f"chain definition is {definition.chain_id!r}, not the config's {chain_id!r}"
        )

    shared = raw.get("lsf")
    if not isinstance(shared, dict):
        raise FlowConfigError("config needs an 'lsf' object with the shared submit settings")
    _only_keys(shared, _SHARED_LSF_KEYS, label="config 'lsf'")
    steps_raw = raw.get("steps")
    if not isinstance(steps_raw, dict):
        raise FlowConfigError("config needs a 'steps' object with each step's settings")
    names = {step.name for step in definition.steps}
    if set(steps_raw) != names:
        raise FlowConfigError(
            "config 'steps' must name exactly the chain's steps "
            f"{sorted(names)}; got {sorted(steps_raw)}"
        )
    steps: dict[str, StepSettings] = {}
    for name, settings_raw in steps_raw.items():
        label = f"config step {name!r}"
        if not isinstance(settings_raw, dict):
            raise FlowConfigError(f"{label} must be an object")
        # Only resources and the attempt cap: never argv, validator, gate, needs or where.
        _only_keys(settings_raw, _STEP_SETTING_KEYS, label=label)
        step_lsf = settings_raw.get("lsf")
        if not isinstance(step_lsf, dict):
            raise FlowConfigError(f"{label} needs an 'lsf' object")
        _only_keys(step_lsf, _STEP_LSF_KEYS, label=f"{label} 'lsf'")
        steps[name] = StepSettings(
            lsf=parse_lsf_settings({**shared, **step_lsf}),
            max_attempts=_int(settings_raw, "max_attempts", DEFAULT_MAX_ATTEMPTS, 1),
        )

    recordings_raw = raw.get("recordings")
    recordings: tuple[str, ...] | None = None
    if recordings_raw is not None:
        if not isinstance(recordings_raw, list) or not recordings_raw:
            raise FlowConfigError("'recordings' must be a non-empty list of recording ids, or null")
        recordings = tuple(_safe_name(item, label="a recording id") for item in recordings_raw)
        if len(set(recordings)) != len(recordings):
            raise FlowConfigError("'recordings' names a recording twice")
    config = ChainFlowConfig(
        flow_root=_path(raw, "flow_root"),
        campaign_id=_safe_name(raw.get("campaign_id"), label="'campaign_id'"),
        tasks_dir=_path(raw, "tasks_dir"),
        ops_deployment=ops_deployment,
        lsf_repo=_path(raw, "lsf_repo"),
        definition=definition,
        steps=steps,
        recordings=recordings,
        max_concurrent_lsf_jobs=_int(
            raw, "max_concurrent_lsf_jobs", DEFAULT_MAX_CONCURRENT_LSF_JOBS, 1
        ),
    )
    _reject_v1_state("flow_root", config.flow_root)
    if config.flow_root == config.tasks_dir or config.flow_root in config.tasks_dir.parents:
        raise FlowConfigError("tasks_dir must not be inside flow_root")
    return config


def load_config(path: str | Path) -> ChainFlowConfig:
    return parse_config(_read_json(Path(path), label="campaign config"))


# --------------------------------------------------------------------------
# sealed tasks


def seal_task(chain_id: str, recording_id: str, values: Mapping[str, str]) -> dict[str, Any]:
    """Build one sealed task document. Used by a chain's own sealing command."""

    document: dict[str, Any] = {
        "schema": TASK_SCHEMA,
        "chain_id": chain_id,
        "recording_id": recording_id,
        "values": dict(values),
    }
    document["task_sha256"] = _canonical_sha256(document)
    return document


def load_task(config: ChainFlowConfig, recording_id: str) -> dict[str, Any]:
    """One recording's task, or ``ValueError`` saying why it cannot be driven."""

    if not _SAFE_NAME.fullmatch(recording_id):
        raise ValueError(f"unsafe recording id {recording_id!r}")
    path = config.task_path(recording_id)
    try:
        task = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"task file rejected: {exc}") from exc
    if not isinstance(task, dict) or task.get("schema") != TASK_SCHEMA:
        raise ValueError(f"task schema must be {TASK_SCHEMA!r}")
    if set(task) != _TASK_KEYS:
        raise ValueError(f"task must have exactly the keys {sorted(_TASK_KEYS)}")
    if task["chain_id"] != config.chain_id:
        raise ValueError(f"task is for chain {task['chain_id']!r}, not {config.chain_id!r}")
    if task["recording_id"] != recording_id:
        raise ValueError(f"task names recording {task['recording_id']!r}, not its file stem")
    values = task["values"]
    if not isinstance(values, dict) or set(values) != set(config.definition.task_keys):
        raise ValueError(
            f"task values must be exactly the chain's task keys {sorted(config.definition.task_keys)}"
        )
    for key, value in values.items():
        # One value, one argument: a list or an empty string is refused.
        if not isinstance(value, str) or not value:
            raise ValueError(f"task value {key!r} must be a non-empty string")
    sealed = {key: task[key] for key in task if key != "task_sha256"}
    if task["task_sha256"] != _canonical_sha256(sealed):
        raise ValueError("task does not match its seal (task_sha256)")
    return task


def selected_recordings(config: ChainFlowConfig) -> list[str]:
    if config.recordings is not None:
        return list(config.recordings)
    if not config.tasks_dir.is_dir():
        raise PlanRefused(f"tasks_dir does not exist: {config.tasks_dir}")
    return sorted(path.stem for path in config.tasks_dir.glob("*.json"))


# --------------------------------------------------------------------------
# probes


def _run_probe(
    registry: Mapping[str, probes.Probe], ref: ProbeRef, values: Mapping[str, str],
    *, extra: Mapping[str, str] | None = None,
) -> str:
    """The evidence digest, or ``ProbeNotSatisfied``. A malformed digest is a bug."""

    arguments = {key: values[key] for key in ref.task_keys}
    arguments.update(extra or {})
    digest = registry[ref.name](arguments)
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise RuntimeError(f"probe {ref.name!r} returned no sha256 evidence digest")
    return digest


def _gate_digest(step: Step, values: Mapping[str, str]) -> str | None:
    if step.gate is None:
        return None
    return _run_probe(probes.GATES, step.gate, values)


def _validated(step: Step, values: Mapping[str, str], gate_digest: str | None) -> str:
    extra = {GATE_EVIDENCE_KEY: gate_digest} if gate_digest is not None else None
    return _run_probe(probes.VALIDATORS, step.validator, values, extra=extra)


# --------------------------------------------------------------------------
# plan


def plan(config: ChainFlowConfig) -> dict[str, Any]:
    """What this run can drive. A recording awaiting a gate is listed, never waited on."""

    targets: list[dict[str, str]] = []
    awaiting: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    done = 0
    for recording_id in selected_recordings(config):
        if config.recordings is not None and not config.task_path(recording_id).is_file():
            raise PlanRefused(
                f"recording {recording_id} is named in 'recordings' but has no task file "
                f"{config.task_path(recording_id)}"
            )
        try:
            task = load_task(config, recording_id)
        except ValueError as exc:
            skipped.append({"recording_id": recording_id, "why": str(exc)})
            continue
        reachable: set[str] = set()  # done, or driven in this run
        for step in config.definition.steps:
            if config.sentinel_path(recording_id, step.name).is_file():
                reachable.add(step.name)
                done += 1
                continue
            if not set(step.needs) <= reachable:
                continue  # an earlier step is awaiting a gate
            try:
                _gate_digest(step, task["values"])
            except ProbeNotSatisfied as why:
                awaiting.append({"recording_id": recording_id, "step": step.name,
                                 "gate": step.gate.name if step.gate else "", "why": str(why)})
                continue
            reachable.add(step.name)
            targets.append({"recording_id": recording_id, "step": step.name})
    return {
        "schema": PLAN_SCHEMA,
        "planned_at": time.time(),
        "chain_id": config.chain_id,
        "chain_definition_sha256": config.definition.sha256,
        "campaign_id": config.campaign_id,
        "campaign_root": str(config.campaign_root),
        "needs": {step.name: list(step.needs) for step in config.definition.steps},
        "targets": targets,
        "awaiting": awaiting,
        "skipped": skipped,
        "done_step_count": done,
        "max_concurrent_lsf_jobs": config.max_concurrent_lsf_jobs,
    }


# --------------------------------------------------------------------------
# step: the ordered checks of the addendum


def job_argv(step: Step, values: Mapping[str, str]) -> list[str]:
    """The LSF payload: ``node-run`` wrapping the step's command.

    A step with its own environment passes it to ``node-run`` before ``--``.
    """

    def fill(entry: str) -> str:
        def one(match: re.Match[str]) -> str:
            inner = match.group(1)
            if inner == "attempt_dir":
                return ATTEMPT_PLACEHOLDER
            if inner == "node_scratch":
                return NODE_SCRATCH_PLACEHOLDER
            return values[inner[5:]]

        return _PLACEHOLDER.sub(one, entry)

    environment = resolve_environment(step, values)
    options: list[str] = []
    if environment is not None:
        options = ["--python", str(environment.python),
                   "--identity-file", str(environment.identity_file),
                   "--identity-sha256", environment.identity_sha256]
        for path in environment.pythonpath:
            options += ["--pythonpath", str(path)]
    return ["-m", "fisheye.flow.chain", "node-run", *options, "--",
            *(fill(entry) for entry in step.argv)]


def _tracked_changes(deployment: Path, runner: Exec) -> str | None:
    """Tracked files that differ from HEAD (empty when clean); ``None`` if git fails."""

    completed = runner(
        ["git", "-C", str(deployment), "status", "--porcelain", "--untracked-files=no"]
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _attempt_count(step_dir: Path) -> int:
    return sum(
        1 for path in step_dir.glob("attempt-*") if path.name.split("-", 1)[1].isdigit()
    )


def _validate_once_visible(
    step: Step, values: Mapping[str, str], gate_digest: str | None, destination: Path,
    *, clock, sleep,
) -> str:
    """Validate after a job; allow for ws1 not seeing the destination yet."""

    deadline = clock() + DESTINATION_VISIBILITY_TIMEOUT_S
    while True:
        _revalidate(destination.parent)
        try:
            return _validated(step, values, gate_digest)
        except ProbeNotSatisfied:
            if destination.exists() or clock() >= deadline:
                raise
        sleep(DESTINATION_VISIBILITY_POLL_S)


def run_step(
    config: ChainFlowConfig,
    recording_id: str,
    step_name: str,
    *,
    runner: Exec = _exec,
    cache: BjobsCache | None = None,
    bsub_runner=None,
    clock=time.time,
    sleep=time.sleep,
) -> int:
    def say(message: str) -> None:
        print(f"{step_name} {recording_id}: {message}", file=sys.stderr)

    if not _SAFE_NAME.fullmatch(recording_id) or not _SAFE_NAME.fullmatch(step_name):
        say("unsafe recording id or step name")
        return EXIT_REFUSED
    step = config.definition.step(step_name)
    if step is None:
        say(f"chain {config.chain_id} has no such step")
        return EXIT_REFUSED
    sentinel = config.sentinel_path(recording_id, step_name)
    if sentinel.is_file():
        say(f"already done ({sentinel})")
        return EXIT_DONE
    if config.recordings is not None and recording_id not in config.recordings:
        say("not in this config's 'recordings'")
        return EXIT_REFUSED
    try:
        task = load_task(config, recording_id)
    except ValueError as exc:
        say(str(exc))
        return EXIT_REFUSED
    values: Mapping[str, str] = task["values"]
    try:
        environment = resolve_environment(step, values)
    except FlowConfigError as exc:
        say(str(exc))
        return EXIT_REFUSED
    missing = [need for need in step.needs
               if not config.sentinel_path(recording_id, need).is_file()]
    if missing:
        say(f"needs {missing} first")
        return EXIT_REFUSED

    # One commit on both sides: the code that validates on ws1 is the code
    # that ran on the cluster.
    ops_commit = _git_head(config.ops_deployment, runner)
    lsf_commit = _git_head(config.lsf_repo, runner)
    if not ops_commit or not lsf_commit or ops_commit != lsf_commit:
        say(f"deployments are not at one commit: ops_deployment={ops_commit} lsf_repo={lsf_commit}")
        return EXIT_REFUSED
    # The sentinel records that commit as the code that ran, so it must be
    # all of the code: no tracked file may differ from it.
    for label, deployment in (("ops_deployment", config.ops_deployment),
                              ("lsf_repo", config.lsf_repo)):
        changes = _tracked_changes(deployment, runner)
        if changes is None or changes:
            say(f"{label} has tracked changes or cannot be checked: {deployment}")
            return EXIT_REFUSED

    # Check 1: the gate, again, just before anything is submitted.
    try:
        gate_digest = _gate_digest(step, values)
    except ProbeNotSatisfied as why:
        say(f"gate {step.gate.name} does not hold: {why}")
        return EXIT_REFUSED

    destination = Path(values[step.destination])
    _revalidate(destination.parent)
    step_dir = config.step_dir(recording_id, step_name)
    attempt_dir: Path | None = None
    job_id: str | None = None

    # Check 2: already published and valid means done, with nothing submitted.
    try:
        evidence = _validated(step, values, gate_digest)
    except ProbeNotSatisfied as why:
        evidence = None
        not_valid = str(why)
    if evidence is None:
        settings = config.steps[step_name].lsf
        cache = cache or scheduler_cache(config.lsf_state_dir, settings, clock=clock)
        latest = latest_attempt_dir(step_dir)
        # A csub submission of unknown outcome is settled first: its job is
        # adopted (and attached to below), or the attempt is recorded as never
        # submitted. Until the listing can tell, nothing new is submitted.
        try:
            settle_unknown_submission(latest, settings=settings, cache=cache, clock=clock)
        except (RuntimeError, OSError, ValueError) as exc:
            say(str(exc))
            return EXIT_FAILED
        if not attachable(latest):
            # Check 5: present but not valid is an operator incident, not a retry.
            if destination.exists():
                say(f"destination exists but does not validate ({not_valid}): {destination}")
                return EXIT_REFUSED
            # Check 4: absent. A new attempt, up to the cap.
            cap = config.steps[step_name].max_attempts
            if _attempt_count(step_dir) >= cap:
                say(f"attempt cap reached ({cap}); the destination is still absent")
                return EXIT_REFUSED
            # A step's own environment must be the one the task sealed before
            # a job is spent on it. The node checks again before it launches,
            # so an attempt that is already running is attached to unchecked.
            if environment is not None:
                try:
                    check_environment(environment)
                except FlowConfigError as exc:
                    say(str(exc))
                    return EXIT_REFUSED
            # csub's sandbox sees only its mounts: a destination outside a
            # read-write one could never be published, so no job is spent.
            if settings.backend == "csub" and settings.csub is not None:
                problem = settings.csub.mount_problem(
                    "the step's destination folder", destination.parent, "rw")
                if problem:
                    say(problem)
                    return EXIT_REFUSED
        # Check 3 (attach to a live attempt) or check 4 (submit one).
        try:
            result = run_attempt(
                step_dir,
                job_name=f"palette_flow_{config.chain_id}_{config.campaign_id}_{recording_id}_{step_name}"[:120],
                remote_repo=config.lsf_repo,
                argv=job_argv(step, values),
                settings=settings,
                cache=cache,
                bsub_runner=bsub_runner,
                clock=clock,
                sleep=sleep,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            say(f"could not submit or wait: {exc}")
            return EXIT_FAILED
        attempt_dir, job_id = result.attempt_dir, result.job_id
        say(f"exit {result.exit_code} ({result.reason})")
        # The command's own exit codes are not interpreted: nonzero is "failed".
        if result.exit_code != EXIT_DONE:
            return EXIT_FAILED
        try:
            evidence = _validate_once_visible(step, values, gate_digest, destination,
                                              clock=clock, sleep=sleep)
        except ProbeNotSatisfied as why:
            say(f"job exited 0 but the destination does not validate: {why}; not done")
            return EXIT_FAILED

    # No attempt may have run (check 2), so the folder may not exist yet.
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(sentinel, {
        "schema": SENTINEL_SCHEMA,
        "workflow": WORKFLOW,
        "chain_id": config.chain_id,
        "chain_definition_sha256": config.definition.sha256,
        "campaign_id": config.campaign_id,
        "recording_id": recording_id,
        "step": step_name,
        "job_key": f"{WORKFLOW}:{config.chain_id}:{config.campaign_id}:{recording_id}:{step_name}",
        "task_path": str(config.task_path(recording_id)),
        "task_sha256": task["task_sha256"],
        "destination": str(destination),
        "validator": step.validator.name,
        "evidence_digest": f"sha256:{evidence}",
        "gate": step.gate.name if step.gate else None,
        "gate_evidence_digest": f"sha256:{gate_digest}" if gate_digest else None,
        "attempt_dir": str(attempt_dir) if attempt_dir else None,
        "lsf_job_id": job_id,
        "deployment": str(config.lsf_repo),
        "deployment_commit": lsf_commit,
        "ops_deployment": str(config.ops_deployment),
        "ops_deployment_commit": ops_commit,
        # Only a step that declares its own environment records one, so the
        # sentinels of every other step are what they were.
        **({"environment": environment.record()} if environment is not None else {}),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "recorded_at": time.time(),
    })
    say(f"done ({sentinel})")
    return EXIT_DONE


# --------------------------------------------------------------------------
# node-run: on the compute node. The command's stdout passes straight through
# (fisheye.flow.lsf.job_script redirects it into result.json).


class _Terminated(Exception):
    pass


def node_run(
    argv: Sequence[str],
    *,
    environment: ResolvedEnvironment | None = None,
    environ: Mapping[str, str] = os.environ,
    scratch_base: Callable[..., Path] = node_scratch_base,
    run: Callable[..., Any] = subprocess.run,
) -> int:
    """Run one step command with job-local scratch; never leave scratch behind.

    With ``environment`` the command runs under that interpreter instead of
    Palette's, after the environment is checked against what the task sealed.
    """

    if not argv:
        print("node-run needs a command after '--'", file=sys.stderr)
        return EXIT_REFUSED
    if environment is not None:
        try:
            check_environment(environment)
        except FlowConfigError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED

    def terminated(signum, _frame):
        raise _Terminated(signal.Signals(signum).name)

    previous = {sig: signal.signal(sig, terminated)
                for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    scratch: Path | None = None
    try:
        scratch = Path(tempfile.mkdtemp(
            prefix=f"palette_flow_chain_{environ.get('LSB_JOBID') or os.getpid()}_",
            dir=scratch_base(environ),
        ))
        work = scratch / "work"
        work.mkdir()
        # No step may open the registry from a node. Point it at a path that
        # must stay absent, switch writes off, and fail if anything creates it.
        guard = scratch / REGISTRY_GUARD_NAME
        env = {**environ, "PALETTE_REGISTRY_PATH": str(guard), REGISTRY_WRITES_DISABLED_ENV: "1"}
        interpreter = sys.executable
        if environment is not None:
            # The other interpreter sees its own packages and the sealed
            # folders only: not Palette's source tree, not the user's site.
            interpreter = str(environment.python)
            for name in _FOREIGN_ENV_DROPPED:
                env.pop(name, None)
            env["PYTHONNOUSERSITE"] = "1"
            # Neither the deployment (the working directory) nor the script's
            # own folder goes on sys.path: only the sealed folders do.
            env["PYTHONSAFEPATH"] = "1"
            # A model library writes caches (compiled kernels, config) under
            # HOME; give it one in job scratch, removed with the job.
            home = scratch / "home"
            home.mkdir()
            env["HOME"] = str(home)
            env["XDG_CACHE_HOME"] = str(home / ".cache")
            if environment.pythonpath:
                env["PYTHONPATH"] = os.pathsep.join(str(path) for path in environment.pythonpath)
        command = [interpreter,
                   *(entry.replace(NODE_SCRATCH_PLACEHOLDER, str(work)) for entry in argv)]
        code = int(run(command, env=env).returncode)
        if guard.exists():
            print("the step opened a Palette registry on a compute node; not done", file=sys.stderr)
            return code or EXIT_FAILED
        return code
    except _Terminated as exc:
        print(f"node-run stopped by {exc}", file=sys.stderr)
        return EXIT_FAILED
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


# --------------------------------------------------------------------------
# status: NFS only; never contacts a login node.


def status_rows(config: ChainFlowConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for recording_id in selected_recordings(config):
        for step in config.definition.steps:
            row: dict[str, Any] = {"recording_id": recording_id, "step": step.name,
                                   "state": "not started", "detail": ""}
            attempt = latest_attempt_dir(config.step_dir(recording_id, step.name))
            if config.sentinel_path(recording_id, step.name).is_file():
                row["state"] = "done"
            elif attempt is not None:
                if attachable(attempt):
                    row["state"] = "running"
                    row["detail"] = attempt.name
                else:
                    code, _ = read_exit(attempt)
                    if code is None:
                        reason = unfinished_reason(attempt)
                    elif code == EXIT_DONE:
                        reason = "job exited 0 but ws1 wrote no sentinel (destination not validated)"
                    else:
                        reason = "command failed"
                    row["state"] = "failed"
                    row["exit_code"] = code
                    row["detail"] = f"exit {code}: {reason} ({attempt})"
            rows.append(row)
    return rows


def _print_status(config: ChainFlowConfig) -> None:
    rows = status_rows(config)
    for row in rows:
        print(f"{row['recording_id']:<48} {row['step']:<20} {row['state']:<12} {row['detail']}")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    summary = ", ".join(f"{counts[state]} {state}" for state in
                        ("done", "running", "failed", "not started") if state in counts)
    print(f"{config.chain_id}/{config.campaign_id}: {len(rows)} steps: {summary or 'none'}")


# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["node-run"]:
        rest = arguments[1:]
        if rest[:1] == ["--"] or "--" not in rest:
            return node_run(rest[1:] if rest[:1] == ["--"] else rest)
        # Options before '--' name the step's own environment (see job_argv).
        split = rest.index("--")
        options = argparse.ArgumentParser(prog="python -m fisheye.flow.chain node-run")
        options.add_argument("--python", type=Path, required=True)
        options.add_argument("--identity-file", type=Path, required=True)
        options.add_argument("--identity-sha256", required=True)
        options.add_argument("--pythonpath", type=Path, action="append", default=[])
        named = options.parse_args(rest[:split])
        try:
            environment = require_environment_shape(ResolvedEnvironment(
                kind=ENVIRONMENT_KIND_PINNED_ENV_DIR,
                python=named.python,
                identity_file=named.identity_file,
                identity_sha256=named.identity_sha256,
                pythonpath=tuple(named.pythonpath),
            ), label="node-run environment")
        except FlowConfigError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        return node_run(rest[split + 1:], environment=environment)
    parser = argparse.ArgumentParser(prog="python -m fisheye.flow.chain")
    parser.add_argument("command", choices=("plan", "step", "status", "controller"))
    parser.add_argument("recording_id", nargs="?")
    parser.add_argument("step_name", nargs="?")
    parser.add_argument("--config", type=Path, required=True, help="campaign config")
    args = parser.parse_args(arguments)
    try:
        config = load_config(args.config)
    except FlowConfigError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if args.command == "controller":
        # For scripts/palette_flow.sh: Snakemake's directory, the lock, the job cap.
        print(config.controller_dir)
        print(config.controller_lock)
        print(config.max_concurrent_lsf_jobs)
        return EXIT_DONE
    try:
        if args.command == "status":
            _print_status(config)
            return EXIT_DONE
        if args.command == "plan":
            print(json.dumps(plan(config), indent=2, sort_keys=True))
            return EXIT_DONE
    except PlanRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if not (args.recording_id and args.step_name):
        parser.error("step needs a recording id and a step name")
    return run_step(config, args.recording_id, args.step_name)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
