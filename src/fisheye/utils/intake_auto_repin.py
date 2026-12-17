#!/usr/bin/env python3
"""Deploy each green, additive-only merge to main to live intake (auto re-pin).

Standing policy (AGENTS.md, "Intake auto-deploy rule", approved 2026-12-08):
a merge to ``main`` that is green on Main integration, adds only additive
registry migrations, and lands while no delivery is in flight is re-pinned to
live intake by this job. Everything else stops here and alerts.

One run, from cron every 15 minutes, in a deployment of its own (it never
re-pins itself):

1. Read the live pin: the crontab line tagged ``# palette_citrus_v2_intake``
   (``cd .../ops-<sha>``) and the poller config's ``submit.repo``
   (``.../intake-<sha>``). Both must name one commit, and it must be the pin
   this job last recorded; otherwise stop (``--adopt-live-pin`` after a
   deliberate manual re-pin).
2. Trigger: ``origin/main`` descends from the live pin, differs from it, and
   the "Main integration" workflow concluded ``success`` on that exact commit.
3. Gates (each refusal changes nothing and is recorded): HOLD file, new
   non-additive migrations, a delivery in flight (every ``<key>.submitted``
   needs a terminal marker; ``registration_failed`` is NOT terminal), and the
   environment (state-dir locks reachable, cluster host reachable by ssh).
4. Deploy exactly as the manual procedure: source worktree and
   ``scripts/deploy_palette_cluster_worktree.sh``; a locked detached ws1
   worktree; new crontab/config built from the live copies, each differing by
   exactly one line; installed under the poller and registrar locks with the
   in-flight check repeated under them, backups first, restore on failure.
5. Verify the next 5-minute tick from the logs; roll back under the locks
   (never past a delivery the new pin already submitted) when it fails.
6. Optional image hook (off by default) after a verified re-pin; it never
   blocks or rolls back intake.

The default mode only observes: it records the decision and alerts on what it
would do. ``--apply`` acts. Every run writes a JSON receipt and appends one
line to ``auto_repin.log.jsonl`` under ``record_dir``.

Design note: docs/design/2026-12-08-intake-auto-repin/README.md.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from fisheye.shared import email_delivery

INTAKE_TAG = "# palette_citrus_v2_intake"
TERMINAL_MARKERS = ("registered", "import_failed", "registration_refused", "attached_unresolved")
FAILURE_MARKERS = ("registration_failed", "registration_refused")
MIGRATIONS_PATH = "src/fisheye/registry/migrations.py"
EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2
_OPS_CD = re.compile(r"\bcd\s+(\S*/ops-([0-9a-f]{7,40}))(?=\s|;|&|$)")
_INTAKE_REPO = re.compile(r"/intake-([0-9a-f]{7,40})/?$")
_FAILURE_LINE = re.compile(r"registration (?:failed|refused): key=([0-9a-f]{64})")
# Traceback lines in a new tick that come from the host, not from the code:
# they neither prove nor disprove the new pin, so they never cause a rollback.
_ENVIRONMENT_ERRORS = ("Key has expired", "Permission denied")


class AutoRepinError(RuntimeError):
    """A step failed; ``reason`` is the stable key used for alert rate-limiting."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


# --------------------------------------------------------------------------- config


def _path(value: str) -> Path:
    return Path(os.path.expanduser(str(value)))


@dataclass(frozen=True)
class Config:
    main_repo: Path
    poller_config: Path
    ops_root: Path
    source_worktree_root: Path
    cluster_deploy_root: Path
    record_dir: Path
    hold_file: Path
    poller_log: Path
    registrar_log: Path
    state_dir: Path | None = None
    remote: str = "origin"
    branch: str = "main"
    github_repo: str = "jmdelahanty/palette"
    workflow_name: str = "Main integration"
    git_ssh_command: str | None = None
    verify_host: str = "login1-citrus-poller"
    lock_timeout_s: float = 900.0
    stale_in_flight_s: float = 6 * 3600.0
    tick_period_s: int = 300
    tick_grace_s: int = 240
    tick_deadline_s: int = 900
    tick_poll_s: float = 15.0
    command_timeout_s: float = 1800.0
    alerts: Mapping[str, Any] = field(default_factory=dict)
    image_build: Mapping[str, Any] = field(default_factory=lambda: {"mode": "none"})

    @classmethod
    def load(cls, path: Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: config must be a JSON object")
        paths = ("main_repo", "poller_config", "ops_root", "source_worktree_root",
                 "cluster_deploy_root", "record_dir", "hold_file", "poller_log", "registrar_log")
        missing = [key for key in paths if key not in raw]
        if missing:
            raise ValueError(f"{path}: missing {missing}")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known - {"comment"})
        if unknown:
            raise ValueError(f"{path}: unknown keys {unknown}")
        values = {key: value for key, value in raw.items() if key in known}
        for key in (*paths, "state_dir"):
            if values.get(key) is not None:
                values[key] = _path(values[key])
        image = dict(values.get("image_build") or {"mode": "none"})
        if image.get("mode") not in {"none", "command"}:
            raise ValueError(f"{path}: image_build.mode must be 'none' or 'command'")
        if image["mode"] == "command" and not (
            isinstance(image.get("argv"), list) and image["argv"]
            and all(isinstance(item, str) for item in image["argv"])
        ):
            raise ValueError(f"{path}: image_build.argv must be a non-empty list of strings")
        values["image_build"] = image
        return cls(**values)


# --------------------------------------------------------------------------- host seam


@dataclass
class Result:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class Host:
    """Everything that touches the machine. Tests replace it."""

    def run(self, argv: Sequence[str], *, cwd: Path | None = None,
            env: Mapping[str, str] | None = None, timeout: float | None = None) -> Result:
        merged = None if env is None else {**os.environ, **env}
        try:
            done = subprocess.run(list(argv), cwd=cwd, env=merged, capture_output=True,
                                  text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            return Result(124, exc.stdout or "", f"timed out after {timeout} s")
        except OSError as exc:
            return Result(127, "", str(exc))
        return Result(done.returncode, done.stdout, done.stderr)

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def send_mail(self, message, alerts: Mapping[str, Any]) -> dict:
        config = email_delivery.SmtpConfig(
            host=str(alerts.get("smtp_host", "proofpointrelayjrc.hhmi.org")),
            port=int(alerts.get("smtp_port", 25)),
        )
        return email_delivery.send(message, config)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- live pin


@dataclass(frozen=True)
class LivePin:
    sha: str
    short: str
    ops_path: Path
    cluster_repo: Path
    crontab_text: str
    config_text: str


def _git(host: Host, cfg: Config, *args: str, cwd: Path | None = None) -> Result:
    env = {"GIT_SSH_COMMAND": cfg.git_ssh_command} if cfg.git_ssh_command else None
    return host.run(["git", "-C", str(cwd or cfg.main_repo), *args], env=env,
                    timeout=cfg.command_timeout_s)


def _must(result: Result, reason: str, what: str) -> str:
    if result.returncode != 0:
        raise AutoRepinError(reason, f"{what} failed ({result.returncode}): {result.stderr.strip()[-500:]}")
    return result.stdout


def read_live_pin(cfg: Config, host: Host) -> LivePin:
    crontab = _must(host.run(["crontab", "-l"]), "live_pin_unreadable", "crontab -l")
    tagged = [line for line in crontab.splitlines() if line.rstrip().endswith(INTAKE_TAG)]
    if len(tagged) != 1:
        raise AutoRepinError("live_pin_unreadable", f"expected one '{INTAKE_TAG}' line, found {len(tagged)}")
    matches = _OPS_CD.findall(tagged[0])
    if len(matches) != 1:
        raise AutoRepinError("live_pin_unreadable", "the intake line must cd into exactly one ops-<sha>")
    ops_text, ops_short = matches[0]
    config_text = cfg.poller_config.read_text()
    repo = (json.loads(config_text).get("submit") or {}).get("repo")
    found = _INTAKE_REPO.search(str(repo or ""))
    if not found:
        raise AutoRepinError("live_pin_unreadable", f"poller submit.repo is not an intake-<sha> path: {repo!r}")
    if found.group(1) != ops_short:
        raise AutoRepinError("live_pin_split",
                             f"crontab runs ops-{ops_short} but the poller submits from intake-{found.group(1)}")
    ops_path, cluster_repo = _path(ops_text), Path(repo)
    shas = {
        str(ops_path): _must(_git(host, cfg, "rev-parse", "HEAD", cwd=ops_path), "live_pin_unreadable",
                             "rev-parse ops deployment").strip(),
        str(cluster_repo): _must(_git(host, cfg, "rev-parse", "HEAD", cwd=cluster_repo), "live_pin_unreadable",
                                 "rev-parse cluster deployment").strip(),
    }
    if len(set(shas.values())) != 1 or not next(iter(shas.values())).startswith(ops_short):
        raise AutoRepinError("live_pin_split", f"deployments disagree with their names: {shas}")
    sha = next(iter(shas.values()))
    return LivePin(sha, sha[:8], ops_path, cluster_repo, crontab, config_text)


# --------------------------------------------------------------------------- gates


def _literal_migrations(source: str) -> tuple[list[int], set[int]]:
    """MIGRATION_METHODS versions and ADDITIVE_MIGRATIONS, parsed (never executed)."""

    versions: list[int] | None = None
    additive: set[int] | None = None
    for node in ast.parse(source).body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = {target.id for target in targets if isinstance(target, ast.Name)}
        if "MIGRATION_METHODS" in names:
            versions = [int(item[0]) for item in ast.literal_eval(node.value)]
        if "ADDITIVE_MIGRATIONS" in names:
            call = node.value
            if not (isinstance(call, ast.Call) and getattr(call.func, "id", None) == "frozenset"):
                raise AutoRepinError("migrations_unreadable", "ADDITIVE_MIGRATIONS is not frozenset({...})")
            additive = {int(value) for value in ast.literal_eval(call.args[0])} if call.args else set()
    if versions is None or additive is None:
        raise AutoRepinError("migrations_unreadable", "MIGRATION_METHODS or ADDITIVE_MIGRATIONS not found")
    return versions, additive


def migration_gate(cfg: Config, host: Host, live_sha: str, target_sha: str) -> dict:
    def at(sha: str) -> tuple[list[int], set[int]]:
        text = _must(_git(host, cfg, "show", f"{sha}:{MIGRATIONS_PATH}"), "migrations_unreadable",
                     f"git show {sha[:8]}:{MIGRATIONS_PATH}")
        return _literal_migrations(text)

    live_versions, _ = at(live_sha)
    target_versions, target_additive = at(target_sha)
    newer = sorted(v for v in target_versions if v > max(live_versions, default=0))
    blocking = [v for v in newer if v not in target_additive]
    return {"live_latest": max(live_versions, default=0), "new": newer, "non_additive": blocking}


def main_integration(cfg: Config, host: Host, sha: str) -> str:
    """``success``, ``pending``, ``missing`` or the failing conclusion."""

    result = host.run(["gh", "run", "list", "-R", cfg.github_repo, "--commit", sha, "--limit", "50",
                       "--json", "name,status,conclusion,createdAt"], timeout=120)
    runs = json.loads(_must(result, "github_unreachable", "gh run list"))
    runs = sorted((run for run in runs if run.get("name") == cfg.workflow_name),
                  key=lambda run: run.get("createdAt") or "")
    if not runs:
        return "missing"
    latest = runs[-1]
    if latest.get("status") != "completed":
        return "pending"
    return str(latest.get("conclusion") or "unknown")


def in_flight(state_dir: Path) -> list[dict]:
    """Submitted keys without a terminal marker, with their newest marker time."""

    keys = []
    for submitted in sorted(state_dir.glob("*.submitted")):
        key = submitted.name[: -len(".submitted")]
        if any((state_dir / f"{key}.{marker}").exists() for marker in TERMINAL_MARKERS):
            continue
        markers = [path for path in state_dir.glob(f"{key}.*")]
        newest = max(path.stat().st_mtime for path in markers)
        states = sorted(path.name[len(key) + 1:] for path in markers)
        keys.append({"key": key, "markers": states, "newest_marker_epoch": newest,
                     "submitted_epoch": submitted.stat().st_mtime})
    return keys


def failing_keys(state_dir: Path) -> set[str]:
    return {path.name.split(".", 1)[0] for marker in FAILURE_MARKERS
            for path in state_dir.glob(f"*.{marker}")}


def environment_gate(cfg: Config, host: Host, state_dir: Path) -> str | None:
    for name in ("poller.lock", "registrar.lock"):
        lock = state_dir / name
        if not os.access(lock, os.R_OK | os.W_OK):
            return f"{lock} is not readable and writable (Kerberos?)"
    probe = host.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", cfg.verify_host, "true"],
                     timeout=60)
    if probe.returncode != 0:
        return f"ssh {cfg.verify_host} failed: {probe.stderr.strip()[-300:]}"
    return None


# --------------------------------------------------------------------------- deploy and install


def deploy(cfg: Config, host: Host, sha: str) -> dict:
    """The manual procedure: cluster deployment from a source worktree, then the ws1 worktree."""

    short = sha[:8]
    source = cfg.source_worktree_root / f"intake-deploy-src-{short}"
    branch = f"agent/palette/intake-deploy-{short}"
    if source.exists():
        head = _must(_git(host, cfg, "rev-parse", "HEAD", cwd=source), "deploy_failed", "rev-parse source").strip()
        if head != sha:
            raise AutoRepinError("deploy_failed", f"{source} exists at {head}, expected {sha}")
    else:
        _must(_git(host, cfg, "worktree", "add", "-b", branch, str(source), sha), "deploy_failed",
              "git worktree add (source)")
    cluster = cfg.cluster_deploy_root / f"intake-{short}"
    env = {"GIT_SSH_COMMAND": cfg.git_ssh_command} if cfg.git_ssh_command else None
    out = _must(host.run(["scripts/deploy_palette_cluster_worktree.sh", "--destination", str(cluster)],
                         cwd=source, env=env, timeout=cfg.command_timeout_s),
                "deploy_failed", "deploy_palette_cluster_worktree.sh")
    fields = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("+"))
    if fields.get("status") not in {"deployed", "already_deployed"} or fields.get("palette_commit") != sha:
        raise AutoRepinError("deploy_failed", f"cluster deployment did not report {sha}: {fields}")
    ops = cfg.ops_root / f"ops-{short}"
    if not ops.exists():
        _must(_git(host, cfg, "worktree", "add", "--detach", str(ops), sha), "deploy_failed",
              "git worktree add (ops)")
        _must(_git(host, cfg, "worktree", "lock", "--reason", f"intake ops deployment {short}", str(ops)),
              "deploy_failed", "git worktree lock (ops)")
    head = _must(_git(host, cfg, "rev-parse", "HEAD", cwd=ops), "deploy_failed", "rev-parse ops").strip()
    if head != sha:
        raise AutoRepinError("deploy_failed", f"{ops} is at {head}, expected {sha}")
    return {"source_worktree": str(source), "cluster_repo": str(cluster), "ops_path": str(ops),
            "cluster_status": fields.get("status")}


def _one_line_change(old: str, new: str, what: str) -> list[str]:
    diff = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
            if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    removed = [line for line in diff if line.startswith("-")]
    added = [line for line in diff if line.startswith("+")]
    if len(removed) != 1 or len(added) != 1:
        raise AutoRepinError("not_one_line", f"{what}: expected exactly one changed line, got {diff}")
    return diff


def build_new_files(live: LivePin, sha: str, cfg: Config) -> tuple[str, str, dict]:
    short = sha[:8]
    old_ops = f"ops-{live.short}"
    lines = live.crontab_text.splitlines(keepends=True)
    new_lines = []
    for line in lines:
        if line.rstrip().endswith(INTAKE_TAG):
            if line.count(old_ops) != 1:
                raise AutoRepinError("not_one_line", f"the intake line names {old_ops} {line.count(old_ops)} times")
            line = line.replace(old_ops, f"ops-{short}")
        new_lines.append(line)
    new_crontab = "".join(new_lines)
    old_repo = str(live.cluster_repo)
    new_repo = str(cfg.cluster_deploy_root / f"intake-{short}")
    quoted = json.dumps(old_repo)
    if live.config_text.count(quoted) != 1:
        raise AutoRepinError("not_one_line", f"poller config names {old_repo} {live.config_text.count(quoted)} times")
    new_config = live.config_text.replace(quoted, json.dumps(new_repo))
    before, after = json.loads(live.config_text), json.loads(new_config)
    before["submit"]["repo"] = new_repo
    if before != after:
        raise AutoRepinError("not_one_line", "poller config changed beyond submit.repo")
    return new_crontab, new_config, {
        "crontab": _one_line_change(live.crontab_text, new_crontab, "crontab"),
        "config": _one_line_change(live.config_text, new_config, "poller config"),
    }


class _IntakeLocks:
    """Both intake locks, as install_repin_v2.sh takes them (poller, then registrar)."""

    def __init__(self, state_dir: Path, host: Host, timeout: float):
        self.paths = [state_dir / "poller.lock", state_dir / "registrar.lock"]
        self.host, self.timeout, self.handles = host, timeout, []

    def __enter__(self) -> "_IntakeLocks":
        try:
            for path in self.paths:
                handle = open(path, "a")
                self.handles.append(handle)
                waited = 0.0
                while True:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if waited >= self.timeout:
                            raise AutoRepinError("locks_busy", f"{path} held for {self.timeout} s")
                        self.host.sleep(1.0)
                        waited += 1.0
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc) -> None:
        for handle in reversed(self.handles):
            handle.close()
        self.handles = []


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.auto-repin.{os.getpid()}")
    temporary.write_text(text)
    os.replace(temporary, path)


def _set_crontab(host: Host, path: Path) -> None:
    _must(host.run(["crontab", str(path)]), "install_failed", f"crontab {path}")
    current = _must(host.run(["crontab", "-l"]), "install_failed", "crontab -l")
    if current != path.read_text():
        raise AutoRepinError("install_failed", "installed crontab differs from its file")


def install(cfg: Config, host: Host, state_dir: Path, attempt: Path, live: LivePin,
            new_crontab: str, new_config: str) -> dict:
    """Crontab first, then config, under both locks; restore both on any failure."""

    files = {name: attempt / name for name in
             ("crontab.before", "config.before", "crontab.new", "config.new")}
    files["crontab.new"].write_text(new_crontab)
    files["config.new"].write_text(new_config)
    with _IntakeLocks(state_dir, host, cfg.lock_timeout_s):
        flying = in_flight(state_dir)
        if flying:
            raise AutoRepinError("in_flight", f"under the locks: {[k['key'] for k in flying]}")
        current = _must(host.run(["crontab", "-l"]), "install_failed", "crontab -l")
        if current != live.crontab_text or cfg.poller_config.read_text() != live.config_text:
            raise AutoRepinError("live_changed", "crontab or poller config changed since they were read")
        files["crontab.before"].write_text(current)
        files["config.before"].write_text(live.config_text)
        try:
            _set_crontab(host, files["crontab.new"])
            _write_atomic(cfg.poller_config, new_config)
            if cfg.poller_config.read_text() != new_config:
                raise AutoRepinError("install_failed", "installed poller config differs from its file")
        except Exception as exc:
            restored = _restore(cfg, host, files)
            raise AutoRepinError("install_failed", f"{exc}; restored={restored}") from exc
    return {key: str(value) for key, value in files.items()}


def _restore(cfg: Config, host: Host, files: Mapping[str, Path]) -> bool:
    try:
        _set_crontab(host, files["crontab.before"])
        _write_atomic(cfg.poller_config, files["config.before"].read_text())
        return cfg.poller_config.read_text() == files["config.before"].read_text()
    except Exception:
        return False


def rollback(cfg: Config, host: Host, state_dir: Path, files: Mapping[str, str], installed_epoch: float) -> dict:
    """Restore the backups under the locks, unless the new pin already submitted a delivery."""

    paths = {key: Path(value) for key, value in files.items()}
    with _IntakeLocks(state_dir, host, cfg.lock_timeout_s):
        stranded = [k["key"] for k in in_flight(state_dir) if k["submitted_epoch"] >= installed_epoch]
        if stranded:
            return {"rolled_back": False, "reason": "deliveries submitted by the new pin are in flight",
                    "keys": stranded}
        return {"rolled_back": _restore(cfg, host, paths)}


# --------------------------------------------------------------------------- tick verification


def _log_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _new_text(path: Path, offset: int) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(offset)
        return handle.read().decode("utf-8", "replace")


def verify_tick(cfg: Config, host: Host, installed_at: datetime, offsets: Mapping[str, int],
                known_failing: set[str]) -> dict:
    """Wait for the first full intake tick after the install and judge it from the logs.

    The poller prints one line per run (``legacy v1 markers ignored: N`` when
    idle) and the registrar is silent when idle. A tick passes when the poller
    log grew after the next 5-minute boundary plus grace, neither log gained a
    traceback, and no key outside ``known_failing`` newly failed registration.
    """

    epoch = installed_at.timestamp()
    boundary = (int(epoch) // cfg.tick_period_s + 1) * cfg.tick_period_s
    ready_at = boundary + cfg.tick_grace_s
    deadline = epoch + cfg.tick_deadline_s
    while True:
        now = host.now().timestamp()
        poller = _new_text(cfg.poller_log, offsets["poller"])
        if now >= ready_at and poller.strip():
            break
        if now >= deadline:
            return {"ok": False, "verdict": "no_tick", "poller_new": poller[-2000:]}
        host.sleep(cfg.tick_poll_s)
    registrar = _new_text(cfg.registrar_log, offsets["registrar"])
    evidence = {"poller_new": poller[-2000:], "registrar_new": registrar[-2000:]}
    text = poller + registrar
    if "Traceback" in text and any(marker in text for marker in _ENVIRONMENT_ERRORS):
        return {"ok": False, "verdict": "environment", **evidence}
    if "Traceback" in text:
        return {"ok": False, "verdict": "traceback", **evidence}
    new_failures = sorted(set(_FAILURE_LINE.findall(registrar)) - known_failing)
    if new_failures:
        return {"ok": False, "verdict": "new_registration_failure", "keys": new_failures, **evidence}
    return {"ok": True, "verdict": "tick_ok", **evidence}


# --------------------------------------------------------------------------- records and alerts


class Records:
    def __init__(self, cfg: Config, host: Host):
        self.cfg, self.host = cfg, host
        self.dir = cfg.record_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.state.setdefault("alerts_sent", [])

    def save(self) -> None:
        _write_atomic(self.state_path, json.dumps(self.state, indent=2, sort_keys=True) + "\n")

    def attempt_dir(self, started: datetime, short: str) -> Path:
        path = self.dir / "attempts" / f"{started.strftime('%Y%m%dT%H%M%SZ')}-{short}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def finish(self, receipt: dict, attempt: Path | None) -> None:
        receipt["finished_utc"] = _iso(self.host.now())
        if attempt is not None:
            (attempt / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        with (self.dir / "auto_repin.log.jsonl").open("a") as log:
            log.write(json.dumps(receipt, sort_keys=True) + "\n")
        self.save()

    def alert(self, key: str, subject: str, body: str) -> str:
        """Send once per key; returns what happened."""

        if key in self.state["alerts_sent"]:
            return "suppressed"
        alerts = self.cfg.alerts or {}
        recipients = list(alerts.get("to") or [])
        sender = str(alerts.get("sender") or "")
        self.state["alerts_sent"].append(key)
        if not recipients or not sender:
            return "no_recipient"
        message = email_delivery.build_message(
            sender=sender, to=recipients, subject=f"[intake auto-repin] {subject}",
            text_body=body + f"\n\nhost {socket.gethostname()}; records {self.dir}\n",
            message_id_domain="palette.local",
        )
        outbox = _path(alerts.get("outbox") or self.dir / "outbox")
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{_iso(self.host.now())}-{key}")[:120]
        email_delivery.write_outbox(message, outbox, stem)
        if not alerts.get("send", False):
            return "outbox_only"
        try:
            refused = self.host.send_mail(message, alerts)
        except Exception as exc:  # an alert never changes the outcome
            return f"send_failed: {exc}"
        return "sent" if not refused else f"refused: {sorted(refused)}"


# --------------------------------------------------------------------------- the run


def run_once(cfg: Config, host: Host, *, apply: bool, adopt_live_pin: bool = False) -> tuple[int, dict]:
    records = Records(cfg, host)
    started = host.now()
    receipt: dict[str, Any] = {"started_utc": _iso(started), "mode": "apply" if apply else "observe"}
    attempt: Path | None = None

    def stop(decision: str, code: int = EXIT_OK, *, alert: tuple[str, str, str] | None = None, **extra):
        receipt.update(decision=decision, **extra)
        if alert is not None:
            receipt["alert"] = records.alert(*alert)
        records.finish(receipt, attempt)
        return code, receipt

    job_lock = open(records.dir / "job.lock", "a")
    try:
        fcntl.flock(job_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        job_lock.close()
        return EXIT_OK, {"decision": "another_run_active"}
    try:
        try:
            live = read_live_pin(cfg, host)
        except (AutoRepinError, OSError, ValueError) as exc:
            reason = getattr(exc, "reason", "live_pin_unreadable")
            return stop(reason, EXIT_FAILED, alert=(f"live|{reason}|{exc}", "live pin unreadable", str(exc)))
        receipt["live_pin"] = live.sha
        recorded = records.state.get("pin")
        if adopt_live_pin or recorded is None:
            records.state["pin"] = live.sha
            receipt["adopted_pin"] = live.sha
        elif recorded != live.sha:
            return stop("pin_drift", EXIT_FAILED, alert=(
                f"drift|{recorded}|{live.sha}", "live pin moved outside this job",
                f"This job last recorded {recorded}; live intake runs {live.sha}. Nothing was changed. "
                "After a deliberate manual re-pin, run once with --adopt-live-pin."))
        try:
            _must(_git(host, cfg, "fetch", "-q", cfg.remote, cfg.branch), "fetch_failed", "git fetch")
            target = _must(_git(host, cfg, "rev-parse", f"{cfg.remote}/{cfg.branch}"), "fetch_failed",
                           "rev-parse").strip()
        except AutoRepinError as exc:
            return stop(exc.reason, EXIT_FAILED, alert=(f"fetch|{exc}", "cannot read main", str(exc)))
        receipt["target"] = target
        if target == live.sha:
            return stop("up_to_date")
        if _git(host, cfg, "merge-base", "--is-ancestor", live.sha, target).returncode != 0:
            return stop("not_descendant", alert=(f"{target}|not_descendant", "main does not descend from the live pin",
                                                 f"main {target} is not a descendant of live {live.sha}."))
        state_dir = cfg.state_dir or _path(json.loads(live.config_text)["state_dir"])
        gates: dict[str, Any] = {}
        receipt["gates"] = gates
        gates["hold"] = cfg.hold_file.exists()
        if gates["hold"]:
            return stop("hold")
        try:
            gates["main_integration"] = main_integration(cfg, host, target)
            gates["migrations"] = migration_gate(cfg, host, live.sha, target)
        except AutoRepinError as exc:
            return stop(exc.reason, EXIT_FAILED, alert=(f"{target}|{exc.reason}", exc.reason, str(exc)))
        if gates["main_integration"] in {"pending", "missing"}:
            return stop("main_integration_" + gates["main_integration"])
        if gates["main_integration"] != "success":
            return stop("main_integration_failed", alert=(
                f"{target}|ci", f"Main integration {gates['main_integration']} on {target[:8]}",
                f"Main integration concluded {gates['main_integration']!r} on {target}; not deploying."))
        if gates["migrations"]["non_additive"]:
            return stop("non_additive_migration", alert=(
                f"{target}|migration", f"{target[:8]} adds non-additive migrations",
                f"Migrations {gates['migrations']['non_additive']} are not in ADDITIVE_MIGRATIONS. "
                "This re-pin needs Jeremy's word; the job will not deploy it."))
        flying = in_flight(state_dir)
        gates["in_flight"] = flying
        if flying:
            now = host.now().timestamp()
            stale = [k["key"] for k in flying if now - k["newest_marker_epoch"] > cfg.stale_in_flight_s]
            alert = None
            if stale:
                alert = (f"stale|{','.join(stale)}", "delivery stuck in flight",
                         f"Keys {stale} have had no terminal marker for over {cfg.stale_in_flight_s / 3600:.1f} h; "
                         f"they block re-pins to {target}. Markers: {flying}. The job never treats "
                         "registration_failed as settled; resolve the delivery.")
            return stop("in_flight", alert=alert)
        problem = environment_gate(cfg, host, state_dir)
        gates["environment"] = problem or "ok"
        if problem:
            return stop("environment", alert=(f"{target}|environment|{problem}", "environment not ready", problem))
        if not apply:
            return stop("would_deploy", alert=(
                f"{target}|would_deploy", f"would re-pin intake {live.short} -> {target[:8]}",
                f"Observe mode: every gate passed for {target}. Run with --apply to deploy."))

        attempt = records.attempt_dir(started, target[:8])
        try:
            receipt["deploy"] = deploy(cfg, host, target)
            new_crontab, new_config, receipt["diff"] = build_new_files(live, target, cfg)
            offsets = {"poller": _log_size(cfg.poller_log), "registrar": _log_size(cfg.registrar_log)}
            known = failing_keys(state_dir)
            receipt["install"] = install(cfg, host, state_dir, attempt, live, new_crontab, new_config)
        except AutoRepinError as exc:
            if exc.reason == "in_flight":
                return stop("in_flight")
            return stop(exc.reason, EXIT_FAILED, alert=(f"{target}|{exc.reason}", f"re-pin {exc.reason}", str(exc)))
        installed_at = host.now()
        receipt["installed_utc"] = _iso(installed_at)
        records.state["pin"] = target
        records.save()
        receipt["verification"] = verify_tick(cfg, host, installed_at, offsets, known)
        verdict = receipt["verification"]["verdict"]
        if verdict == "tick_ok":
            receipt["image_build"] = image_hook(cfg, host, target)
            return stop("deployed", alert=(f"{target}|deployed", f"intake re-pinned {live.short} -> {target[:8]}",
                                           f"Live intake runs {target}; the first tick passed. Rollback: {live.sha}."))
        if verdict == "environment":
            return stop("deployed_unverified", EXIT_FAILED, alert=(
                f"{target}|environment_tick", "re-pinned but the tick hit an environment error",
                f"Live intake runs {target}, but the first tick failed on the host (e.g. Kerberos), "
                f"so it proves nothing. Not rolled back. Evidence: {receipt['verification']}"))
        receipt["rollback"] = rollback(cfg, host, state_dir, receipt["install"], installed_at.timestamp())
        if receipt["rollback"].get("rolled_back"):
            records.state["pin"] = live.sha
        return stop("rolled_back" if receipt["rollback"].get("rolled_back") else "rollback_refused", EXIT_FAILED,
                    alert=(f"{target}|verify|{verdict}", f"re-pin to {target[:8]} failed its first tick",
                           f"Verdict {verdict}; rollback {receipt['rollback']}. Evidence: {receipt['verification']}"))
    finally:
        job_lock.close()


def image_hook(cfg: Config, host: Host, sha: str) -> dict:
    image = cfg.image_build
    if image.get("mode") != "command":
        return {"mode": "none"}
    argv = [part.format(sha=sha, short=sha[:8], ops_path=str(cfg.ops_root / f"ops-{sha[:8]}"),
                        cluster_repo=str(cfg.cluster_deploy_root / f"intake-{sha[:8]}"))
            for part in image["argv"]]
    result = host.run(argv, timeout=float(image.get("timeout_s", 7200)))
    return {"mode": "command", "argv": argv, "returncode": result.returncode,
            "stdout_tail": result.stdout[-2000:], "stderr_tail": result.stderr[-2000:]}


def main(argv: Sequence[str] | None = None, host: Host | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Act; the default only observes.")
    parser.add_argument("--adopt-live-pin", action="store_true",
                        help="Record the current live pin as this job's own (after a manual re-pin).")
    args = parser.parse_args(argv)
    try:
        cfg = Config.load(_path(args.config))
    except (OSError, ValueError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    code, receipt = run_once(cfg, host or Host(), apply=args.apply, adopt_live_pin=args.adopt_live_pin)
    print(json.dumps({key: receipt.get(key) for key in ("decision", "live_pin", "target", "alert")}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
