"""The runner config: one JSON file, validated before any step runs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

CONFIG_SCHEMA = "palette.flow.intake_config.v1"
V1_STATE_DIR_NAMES = frozenset({".processing_state", ".processing_logs"})
_HOST = re.compile(r"[A-Za-z0-9_.@-]+")
_WALLTIME = re.compile(r"\d+:\d{2}")
_GPU = re.compile(r"[A-Za-z0-9=:_,.\-]+")
_CSUB_GPU = re.compile(r"num=([1-9]\d*)")
_CSUB_SESSION = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_HEX = frozenset("0123456789abcdef")
BACKENDS = ("bsub", "csub")
CSUB_MOUNT_MODES = ("ro", "rw")
# csub's status call reaches a login node, so it has the same floor as
# ``bjobs``: the login-node budget (Jeremy, 2026-10-07) is one check-in every
# 5 to 10 minutes. A lower value in a config is refused.
CSUB_STATUS_MIN_INTERVAL_S = 300
# How long after a csub client call returned its broker may still be working:
# the broker runs ``bjobs`` and then ``bsub``, each for up to its LSF timeout
# (120 s unless the broker's policy sets another), so 2 x 120 s plus a margin.
CSUB_SETTLE_AFTER_S = 300


class FlowConfigError(ValueError):
    """The runner config is unusable; nothing was run."""


@dataclass(frozen=True)
class CsubSettings:
    """What a csub submission needs beyond the shared resources.

    csub's broker submits the job as the user and runs it in a sandbox that
    sees only ``mounts`` (each at its own path) and no home directory. So the
    interpreter and the deployment must be on mounts, and the job is told
    which interpreter to use.
    """

    # A csub client checkout; ``<checkout>/src`` is put on PYTHONPATH for the
    # client call. Nothing is installed.
    checkout: Path
    # The commit that checkout must be at when a job is submitted.
    commit: str
    session: str
    # The broker's state directory for jobs, as ws1 sees it: LSF's own output
    # for job N is ``<broker_jobs_dir>/N/lsf.out``.
    broker_jobs_dir: Path
    # ``(path, "ro" | "rw")``; no mount is inside another.
    mounts: tuple[tuple[str, str], ...]
    # The interpreter ``scripts/py`` runs (``PALETTE_PYTHON``).
    python: Path
    env_identity: Path
    env_identity_sha256: str
    status_min_interval_s: int = CSUB_STATUS_MIN_INTERVAL_S
    # A session listing settles a submission of unknown outcome only if it was
    # fetched this long after the client call returned. Raise it if the
    # broker's policy raises ``lsf.timeout_s`` above 120 s.
    settle_after_s: int = CSUB_SETTLE_AFTER_S

    def mount_of(self, path: Path | str) -> tuple[str, str] | None:
        """The mount that holds ``path`` (paths compared as written)."""

        text = str(path)
        for mount, mode in self.mounts:
            if text == mount or text.startswith(mount + "/"):
                return mount, mode
        return None

    def mount_problem(self, label: str, path: Path | str, mode: str) -> str | None:
        """Why ``path`` is not usable in the sandbox with ``mode``, or None."""

        held = self.mount_of(path)
        if held is None:
            return f"{label} is not on a csub mount: {path}"
        if held[1] != mode:
            wanted = "read-only" if mode == "ro" else "read-write"
            return f"{label} must be on a {wanted} csub mount, but {held[0]} is {held[1]}: {path}"
        return None


@dataclass(frozen=True)
class LsfSettings:
    submit_host: str
    queue: str | None
    ncores: int
    mem_gb: int
    walltime: str
    max_wait_s: int
    poll_s: int
    heartbeat_stale_s: int
    bjobs_min_interval_s: int
    # ``bsub -gpu`` value (e.g. "num=1"); None requests no GPU.
    gpu: str | None = None
    # How a job reaches LSF: "bsub" over ssh (the default), or csub's broker.
    backend: str = "bsub"
    csub: CsubSettings | None = None

    @property
    def scheduler_min_interval_s(self) -> int:
        """The least time between two scheduler status calls for this backend."""

        if self.backend == "csub" and self.csub is not None:
            return self.csub.status_min_interval_s
        return self.bjobs_min_interval_s

    @property
    def walltime_min(self) -> int:
        hours, minutes = self.walltime.split(":")
        return int(hours) * 60 + int(minutes)

    @property
    def gpu_count(self) -> int:
        """GPUs for a csub request; only the plain ``num=N`` form converts."""

        if self.gpu is None:
            return 0
        match = _CSUB_GPU.fullmatch(self.gpu)
        if match is None:
            raise FlowConfigError(f"lsf.gpu {self.gpu!r} has no csub form; use 'num=N'")
        return int(match.group(1))


@dataclass(frozen=True)
class IntakeFlowConfig:
    flow_root: Path
    staging_dir: Path
    destination_root: Path
    registry: Path
    registrar_config: Path
    ops_deployment: Path
    deployments_root: Path
    lsf_repo: Path
    lsf: LsfSettings
    max_consecutive_failures: int = 3
    allow_synthetic_isolated_registry: bool = False

    @property
    def intake_root(self) -> Path:
        return self.flow_root / "intake"

    @property
    def lsf_state_dir(self) -> Path:
        return self.flow_root / "lsf"

    def delivery_dir(self, snapshot_sha: str) -> Path:
        return self.intake_root / snapshot_sha


def _path(raw: Mapping[str, Any], key: str) -> Path:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise FlowConfigError(f"config needs {key!r} as an absolute path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise FlowConfigError(f"{key!r} must be absolute: {value}")
    return path


def _int(raw: Mapping[str, Any], key: str, default: int, minimum: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FlowConfigError(f"{key!r} must be an integer >= {minimum}")
    return value


def _bool(raw: Mapping[str, Any], key: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        raise FlowConfigError(f"{key!r} must be true or false")
    return value


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))
    except OSError:
        return a == b


def _require_isolated_registry(config: "IntakeFlowConfig") -> None:
    """Synthetic admission is for trials only: never with the canonical registry."""

    from fisheye.intake.delivery import CANONICAL_REGISTRY

    try:
        registrar = json.loads(config.registrar_config.read_text())
    except (OSError, ValueError) as exc:
        raise FlowConfigError(f"unreadable registrar config {config.registrar_config}: {exc}") from exc
    registrar_registry = registrar.get("registry") if isinstance(registrar, dict) else None
    if not isinstance(registrar_registry, str) or not registrar_registry:
        raise FlowConfigError("synthetic trials need the registrar config to name its registry")
    for name, path in (("registry", config.registry), ("registrar registry", Path(registrar_registry))):
        if _same_file(path, Path(CANONICAL_REGISTRY)):
            raise FlowConfigError(
                f"allow_synthetic_isolated_registry refuses the canonical registry ({name}: {path})"
            )
    if not _same_file(config.registry, Path(registrar_registry)):
        raise FlowConfigError("synthetic trials need registry and the registrar's registry to be the same file")


def _reject_v1_state(name: str, path: Path) -> None:
    if V1_STATE_DIR_NAMES.intersection(path.parts):
        raise FlowConfigError(f"{name} must never be inside v1 intake state: {path}")


def _abs_path(raw: Mapping[str, Any], key: str, *, label: str) -> Path:
    value = raw.get(key)
    if not isinstance(value, str) or not value.startswith("/") or value != value.rstrip("/"):
        raise FlowConfigError(f"{label}.{key} must be an absolute path with no trailing slash")
    if any(part in ("", ".", "..") for part in value.split("/")[1:]):
        raise FlowConfigError(f"{label}.{key} must be a plain absolute path: {value!r}")
    return Path(value)


def _sha_hex(raw: Mapping[str, Any], key: str, length: int, *, label: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or len(value) != length or not set(value) <= _HEX:
        raise FlowConfigError(f"{label}.{key} must be {length} lowercase hex characters")
    return value


_CSUB_KEYS = frozenset({
    "checkout", "commit", "session", "broker_jobs_dir", "mounts", "python",
    "env_identity", "env_identity_sha256", "status_min_interval_s", "settle_after_s",
})


def parse_csub_settings(raw: Any) -> CsubSettings:
    """Validate ``lsf.csub``. Nothing on disk is read here; ``submit`` checks that."""

    label = "lsf.csub"
    if not isinstance(raw, Mapping):
        raise FlowConfigError("lsf.backend 'csub' needs an 'lsf.csub' object")
    unknown = sorted(set(raw) - _CSUB_KEYS)
    if unknown:
        raise FlowConfigError(f"{label} has unknown keys: {unknown}")
    session = raw.get("session")
    if not isinstance(session, str) or not _CSUB_SESSION.fullmatch(session):
        raise FlowConfigError(f"{label}.session must be 1-64 of letters, digits, '_', '.', '-'")
    mounts_raw = raw.get("mounts")
    if not isinstance(mounts_raw, list) or not mounts_raw:
        raise FlowConfigError(f"{label}.mounts must be a non-empty list of {{path, mode}}")
    mounts: list[tuple[str, str]] = []
    for item in mounts_raw:
        if not isinstance(item, Mapping) or set(item) != {"path", "mode"}:
            raise FlowConfigError(f"{label}.mounts entries must be {{path, mode}}: {item!r}")
        path = str(_abs_path(item, "path", label=f"{label}.mounts[]"))
        if ":" in path or "," in path:
            raise FlowConfigError(f"{label}.mounts[].path must not contain ':' or ',': {path!r}")
        if item["mode"] not in CSUB_MOUNT_MODES:
            raise FlowConfigError(f"{label}.mounts[].mode must be 'ro' or 'rw': {item['mode']!r}")
        mounts.append((path, item["mode"]))
    # No mount inside another. With the read-only and read-write rules that
    # ``submit`` applies, this also means no single mount can hold both the
    # code and the place a job writes, so a whole storage root cannot be one.
    for path, _mode in mounts:
        for other, _other_mode in mounts:
            if path is not other and (path == other or path.startswith(other + "/")):
                raise FlowConfigError(
                    f"{label}.mounts must not nest or repeat: {path} is in {other}")
    settings = CsubSettings(
        checkout=_abs_path(raw, "checkout", label=label),
        commit=_sha_hex(raw, "commit", 40, label=label),
        session=session,
        broker_jobs_dir=_abs_path(raw, "broker_jobs_dir", label=label),
        mounts=tuple(mounts),
        python=_abs_path(raw, "python", label=label),
        env_identity=_abs_path(raw, "env_identity", label=label),
        env_identity_sha256=_sha_hex(raw, "env_identity_sha256", 64, label=label),
        status_min_interval_s=_int(raw, "status_min_interval_s", CSUB_STATUS_MIN_INTERVAL_S,
                                   CSUB_STATUS_MIN_INTERVAL_S),
        settle_after_s=_int(raw, "settle_after_s", CSUB_SETTLE_AFTER_S, CSUB_SETTLE_AFTER_S),
    )
    for name, path in (("python", settings.python), ("env_identity", settings.env_identity)):
        problem = settings.mount_problem(f"{label}.{name}", path, "ro")
        if problem:
            raise FlowConfigError(problem)
    return settings


def parse_lsf_settings(lsf_raw: Any) -> LsfSettings:
    """Validate a runner config's ``lsf`` object (shared by every workflow)."""

    if not isinstance(lsf_raw, Mapping):
        raise FlowConfigError("config needs an 'lsf' object")
    backend = lsf_raw.get("backend", "bsub")
    if backend not in BACKENDS:
        raise FlowConfigError(f"lsf.backend must be one of {list(BACKENDS)}")
    if backend == "bsub" and "csub" in lsf_raw:
        raise FlowConfigError("lsf.csub is only read with lsf.backend 'csub'")
    csub = parse_csub_settings(lsf_raw.get("csub")) if backend == "csub" else None
    host = lsf_raw.get("submit_host")
    if backend == "csub" and host is None:
        host = ""  # csub's client has its own submit host; ours is not used.
    elif not isinstance(host, str) or not _HOST.fullmatch(host):
        raise FlowConfigError("lsf.submit_host must be a plain host alias")
    queue = lsf_raw.get("queue")
    if queue is not None and (not isinstance(queue, str) or not _HOST.fullmatch(queue)):
        raise FlowConfigError("lsf.queue must be a plain queue name or null")
    walltime = lsf_raw.get("walltime", "4:00")
    if not isinstance(walltime, str) or not _WALLTIME.fullmatch(walltime):
        raise FlowConfigError("lsf.walltime must look like H:MM")
    gpu = lsf_raw.get("gpu")
    if gpu is not None and (not isinstance(gpu, str) or not _GPU.fullmatch(gpu)):
        raise FlowConfigError("lsf.gpu must be a plain bsub -gpu value such as 'num=1', or null")
    settings = LsfSettings(
        submit_host=host,
        queue=queue,
        ncores=_int(lsf_raw, "ncores", 1, 1),
        mem_gb=_int(lsf_raw, "mem_gb", 16, 1),
        walltime=walltime,
        max_wait_s=_int(lsf_raw, "max_wait_s", 6 * 3600, 60),
        poll_s=_int(lsf_raw, "poll_s", 60, 5),
        heartbeat_stale_s=_int(lsf_raw, "heartbeat_stale_s", 300, 60),
        # The login-node budget (Jeremy, 2026-10-07): never below 5 minutes.
        bjobs_min_interval_s=_int(lsf_raw, "bjobs_min_interval_s", 300, 300),
        gpu=gpu,
        backend=backend,
        csub=csub,
    )
    if backend == "csub" and settings.gpu_count and queue is None:
        raise FlowConfigError("a csub GPU job needs lsf.queue")
    return settings


def parse_config(raw: Mapping[str, Any]) -> IntakeFlowConfig:
    if raw.get("schema") != CONFIG_SCHEMA:
        raise FlowConfigError(f"config schema must be {CONFIG_SCHEMA!r}")
    lsf = parse_lsf_settings(raw.get("lsf"))
    if lsf.backend != "bsub":
        # Intake saves the identity of the directories it owns, and inside
        # csub's sandbox a mount's source differs from the bsub view, so a
        # delivery begun on one route cannot be finished on the other.
        raise FlowConfigError("intake runs on lsf.backend 'bsub' only")
    config = IntakeFlowConfig(
        flow_root=_path(raw, "flow_root"),
        staging_dir=_path(raw, "staging_dir"),
        destination_root=_path(raw, "destination_root"),
        registry=_path(raw, "registry"),
        registrar_config=_path(raw, "registrar_config"),
        ops_deployment=_path(raw, "ops_deployment"),
        deployments_root=_path(raw, "deployments_root"),
        lsf_repo=_path(raw, "lsf_repo"),
        lsf=lsf,
        max_consecutive_failures=_int(raw, "max_consecutive_failures", 3, 1),
        allow_synthetic_isolated_registry=_bool(raw, "allow_synthetic_isolated_registry"),
    )
    _reject_v1_state("flow_root", config.flow_root)
    if config.allow_synthetic_isolated_registry:
        _require_isolated_registry(config)
    if config.flow_root == config.staging_dir or config.staging_dir in config.flow_root.parents:
        # Discovery walks staging; runner state there would be scanned as deliveries.
        raise FlowConfigError("flow_root must not be inside staging_dir")
    return config


def load_config(path: str | Path) -> IntakeFlowConfig:
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise FlowConfigError(f"unreadable runner config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise FlowConfigError("runner config must be a JSON object")
    return parse_config(raw)


__all__ = [
    "CONFIG_SCHEMA",
    "FlowConfigError",
    "IntakeFlowConfig",
    "LsfSettings",
    "load_config",
    "parse_config",
    "parse_lsf_settings",
]
