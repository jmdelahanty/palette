"""Provider behaviour steps for ``workflows/provider_behavior.smk``.

``python -m fisheye.flow.provider_behavior <plan|chain|status|controller|node-run> --config RUNNER.json``

One campaign drives ``fisheye.utils.materialize_provider_behavior_chain`` once
per recording, from sealed v4 task files an operator prepared beforehand
(``<tasks_dir>/<recording_id>.json``). The runner never chooses sources, run
names or parameters: those are frozen in the task.

- ``plan`` (ws1): which recordings this invocation drives.
- ``chain`` (ws1, one Snakemake local rule per recording): submit one LSF job
  through :mod:`fisheye.flow.lsf`, wait on NFS evidence, then re-validate the
  job's receipt here before writing the sentinel.
- ``node-run`` (compute node): run the chain on node-local scratch and print
  exactly one JSON result document.
- ``status`` (ws1): NFS evidence only; never contacts a login node.

Exit codes: 0 done (sentinel written), 65 refused (deterministic: fix the
task, the config or the deployment), 1 failed (rerun the controller to retry;
the chain reuses stages an earlier attempt already published).

The sentinel ``<flow_root>/provider_behavior/<campaign_id>/<recording_id>/
chain.done.json`` caches Palette's verdict (runner design §4): it is written
only after ``validate_chain_receipt`` accepts the receipt for this exact task.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Iterator, Mapping

from fisheye.flow.config import (
    FlowConfigError,
    LsfSettings,
    _int,
    _path,
    _reject_v1_state,
    parse_lsf_settings,
)
from fisheye.flow.intake import (
    EXIT_DONE,
    EXIT_FAILED,
    EXIT_REFUSED,
    SENTINEL_SCHEMA,
    Exec,
    _exec,
    _git_head,
)
from fisheye.flow.lsf import (
    ATTEMPT_PLACEHOLDER,
    BjobsCache,
    _revalidate,
    attachable,
    build_ssh_bjobs_runner,
    footer_present,
    latest_attempt_dir,
    read_exit,
    run_attempt,
    write_json_atomic,
)

WORKFLOW = "provider_behavior"
CONFIG_SCHEMA = "palette.flow.provider_behavior_config.v1"
PLAN_SCHEMA = "palette.flow.provider_behavior_plan.v1"
NODE_RESULT_SCHEMA = "palette.flow.provider_behavior_node_result.v1"
STEP = "chain"
# Sealed task versions: v4 (exact row rule) and v5 (named row rule).
SEALED_TASK_SCHEMA_VERSIONS = (4, 5)
DEFAULT_MAX_CONCURRENT_LSF_JOBS = 20
RECEIPT_VISIBILITY_TIMEOUT_S = 120
RECEIPT_VISIBILITY_POLL_S = 5
REGISTRY_GUARD_NAME = "registry_must_not_be_opened.sqlite"
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

TaskLoader = Callable[[Path], Mapping[str, Any]]
ReceiptValidator = Callable[..., Mapping[str, Any]]


class PlanRefused(ValueError):
    """The plan names work that cannot be driven; nothing was submitted."""


@dataclass(frozen=True)
class ProviderBehaviorFlowConfig:
    flow_root: Path
    campaign_id: str
    tasks_dir: Path
    ops_deployment: Path
    lsf_repo: Path
    lsf: LsfSettings
    recordings: tuple[str, ...] | None = None
    max_concurrent_lsf_jobs: int = DEFAULT_MAX_CONCURRENT_LSF_JOBS

    @property
    def campaign_root(self) -> Path:
        return self.flow_root / WORKFLOW / self.campaign_id

    @property
    def lsf_state_dir(self) -> Path:
        # One bjobs cache per flow_root. This workflow runs under its own
        # flow_root, never intake's, so intake's cache and locks stay untouched.
        return self.flow_root / "lsf"

    @property
    def controller_dir(self) -> Path:
        # Snakemake's own state (.snakemake/): never shared with intake's.
        return self.flow_root / f"controller_{WORKFLOW}" / self.campaign_id

    @property
    def controller_lock(self) -> Path:
        return self.flow_root / "controller" / f"{WORKFLOW}.{self.campaign_id}.lock"

    def recording_dir(self, recording_id: str) -> Path:
        return self.campaign_root / recording_id

    def task_path(self, recording_id: str) -> Path:
        return self.tasks_dir / f"{recording_id}.json"


# --------------------------------------------------------------------------
# config


def _safe_name(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value):
        raise FlowConfigError(f"{label} must match {_SAFE_NAME.pattern}: {value!r}")
    return value


def parse_config(raw: Mapping[str, Any]) -> ProviderBehaviorFlowConfig:
    if raw.get("schema") != CONFIG_SCHEMA:
        raise FlowConfigError(f"config schema must be {CONFIG_SCHEMA!r}")
    lsf = parse_lsf_settings(raw.get("lsf"))
    recordings_raw = raw.get("recordings")
    recordings: tuple[str, ...] | None = None
    if recordings_raw is not None:
        if not isinstance(recordings_raw, list) or not recordings_raw:
            raise FlowConfigError("'recordings' must be a non-empty list of recording ids, or null")
        recordings = tuple(_safe_name(item, label="a recording id") for item in recordings_raw)
        if len(set(recordings)) != len(recordings):
            raise FlowConfigError("'recordings' names a recording twice")
    config = ProviderBehaviorFlowConfig(
        flow_root=_path(raw, "flow_root"),
        campaign_id=_safe_name(raw.get("campaign_id"), label="'campaign_id'"),
        tasks_dir=_path(raw, "tasks_dir"),
        ops_deployment=_path(raw, "ops_deployment"),
        lsf_repo=_path(raw, "lsf_repo"),
        lsf=lsf,
        recordings=recordings,
        max_concurrent_lsf_jobs=_int(
            raw, "max_concurrent_lsf_jobs", DEFAULT_MAX_CONCURRENT_LSF_JOBS, 1
        ),
    )
    _reject_v1_state("flow_root", config.flow_root)
    if config.flow_root == config.tasks_dir or config.flow_root in config.tasks_dir.parents:
        # Task files are operator input; runner state must never sit beside them.
        raise FlowConfigError("tasks_dir must not be inside flow_root")
    return config


def load_config(path: str | Path) -> ProviderBehaviorFlowConfig:
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise FlowConfigError(f"unreadable runner config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise FlowConfigError("runner config must be a JSON object")
    return parse_config(raw)


# --------------------------------------------------------------------------
# tasks and plan


def sentinel_path(config: ProviderBehaviorFlowConfig, recording_id: str) -> Path:
    return config.recording_dir(recording_id) / f"{STEP}.done.json"


def _chain_load_task(path: Path) -> Mapping[str, Any]:
    from fisheye.utils.materialize_provider_behavior_chain import load_task

    return load_task(path)


def _chain_validate_receipt(source: Any, *, expected_task_sha256: str) -> Mapping[str, Any]:
    from fisheye.utils.materialize_provider_behavior_chain import validate_chain_receipt

    return validate_chain_receipt(source, expected_task_sha256=expected_task_sha256)


def selected_recordings(config: ProviderBehaviorFlowConfig) -> list[str]:
    """The configured allowlist, else every task file in ``tasks_dir``."""

    if config.recordings is not None:
        return list(config.recordings)
    if not config.tasks_dir.is_dir():
        raise PlanRefused(f"tasks_dir does not exist: {config.tasks_dir}")
    return sorted(path.stem for path in config.tasks_dir.glob("*.json"))


def load_sealed_task(
    config: ProviderBehaviorFlowConfig,
    recording_id: str,
    *,
    load_task: TaskLoader = _chain_load_task,
) -> Mapping[str, Any]:
    """One recording's task, or ``ValueError`` saying why it cannot be driven."""

    if not _SAFE_NAME.fullmatch(recording_id):
        raise ValueError(f"unsafe recording id {recording_id!r}")
    path = config.task_path(recording_id)
    try:
        task = load_task(path)
    except (OSError, ValueError) as exc:  # the chain's own refusal is a ValueError
        raise ValueError(f"task file rejected: {exc}") from exc
    if task.get("schema_version") not in SEALED_TASK_SCHEMA_VERSIONS:
        raise ValueError(
            f"task schema_version must be one of {SEALED_TASK_SCHEMA_VERSIONS} (sealed)"
        )
    if task.get("recording_id") != recording_id:
        raise ValueError(
            f"task names recording {task.get('recording_id')!r}, not its file stem"
        )
    if not isinstance(task.get("task_sha256"), str):
        raise ValueError("task carries no task_sha256")
    return task


def plan(
    config: ProviderBehaviorFlowConfig, *, load_task: TaskLoader = _chain_load_task
) -> dict:
    drive: list[str] = []
    skipped: list[dict[str, str]] = []
    for recording_id in selected_recordings(config):
        if config.recordings is not None and not config.task_path(recording_id).is_file():
            raise PlanRefused(
                f"recording {recording_id} is named in 'recordings' but has no task file "
                f"{config.task_path(recording_id)}"
            )
        try:
            load_sealed_task(config, recording_id, load_task=load_task)
        except ValueError as exc:
            skipped.append({"recording_id": recording_id, "why": str(exc)})
        else:
            drive.append(recording_id)
    return {
        "schema": PLAN_SCHEMA,
        "planned_at": time.time(),
        "campaign_id": config.campaign_id,
        "campaign_root": str(config.campaign_root),
        "drive": sorted(drive),
        "skipped": skipped,
        "max_concurrent_lsf_jobs": config.max_concurrent_lsf_jobs,
    }


# --------------------------------------------------------------------------
# chain: one LSF job per recording; the sentinel only after ws1 re-validates.


def node_result_ok(document: Any, recording_id: str, task_sha256: str) -> bool:
    return (
        isinstance(document, dict)
        and document.get("schema") == NODE_RESULT_SCHEMA
        and document.get("verdict") is True
        and document.get("recording_id") == recording_id
        and document.get("task_sha256") == task_sha256
        and isinstance(document.get("receipt_sha256"), str)
    )


def await_receipt_visible(
    receipt: Path,
    *,
    timeout_s: float = RECEIPT_VISIBILITY_TIMEOUT_S,
    poll_s: float = RECEIPT_VISIBILITY_POLL_S,
    clock=time.time,
    sleep=time.sleep,
) -> bool:
    """ws1 can keep a cached "missing" for a file a cluster node just wrote."""

    deadline = clock() + timeout_s
    while True:
        _revalidate(receipt.parent)
        if receipt.is_file():
            return True
        if clock() >= deadline:
            return False
        sleep(poll_s)


def _job_name(config: ProviderBehaviorFlowConfig, recording_id: str) -> str:
    return f"palette_flow_pb_{config.campaign_id}_{recording_id}"[:120]


def chain_step(
    config: ProviderBehaviorFlowConfig,
    recording_id: str,
    *,
    runner: Exec = _exec,
    cache: BjobsCache | None = None,
    bsub_runner=None,
    clock=time.time,
    sleep=time.sleep,
    load_task: TaskLoader = _chain_load_task,
    validate_receipt: ReceiptValidator = _chain_validate_receipt,
) -> int:
    def say(message: str) -> None:
        print(f"{STEP} {recording_id}: {message}", file=sys.stderr)

    if not _SAFE_NAME.fullmatch(recording_id):
        say("unsafe recording id")
        return EXIT_REFUSED
    sentinel = sentinel_path(config, recording_id)
    if sentinel.is_file():
        say(f"already done ({sentinel})")
        return EXIT_DONE
    if config.recordings is not None and recording_id not in config.recordings:
        say("not in this config's 'recordings'")
        return EXIT_REFUSED
    try:
        task = load_sealed_task(config, recording_id, load_task=load_task)
    except ValueError as exc:
        say(str(exc))
        return EXIT_REFUSED
    task_sha256 = str(task["task_sha256"])

    # One commit on both sides (§5.4): the code that validates the receipt on
    # ws1 must be the code that produced it on the cluster.
    ops_commit = _git_head(config.ops_deployment, runner)
    lsf_commit = _git_head(config.lsf_repo, runner)
    if not ops_commit or not lsf_commit or ops_commit != lsf_commit:
        say(f"deployments are not at one commit: ops_deployment={ops_commit} lsf_repo={lsf_commit}")
        return EXIT_REFUSED

    step_dir = config.recording_dir(recording_id) / STEP
    argv = ["-m", "fisheye.flow.provider_behavior", "node-run",
            "--task-json", str(config.task_path(recording_id)),
            "--receipt-json", f"{ATTEMPT_PLACEHOLDER}/receipt.json"]
    cache = cache or BjobsCache(config.lsf_state_dir,
                                min_interval_s=config.lsf.bjobs_min_interval_s,
                                query=build_ssh_bjobs_runner(config.lsf.submit_host),
                                clock=clock)
    try:
        result = run_attempt(
            step_dir,
            job_name=_job_name(config, recording_id),
            remote_repo=config.lsf_repo,
            argv=argv,
            settings=config.lsf,
            cache=cache,
            bsub_runner=bsub_runner,
            clock=clock,
            sleep=sleep,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        say(f"could not submit or wait: {exc}")
        return EXIT_FAILED
    document = result.document
    say(f"exit {result.exit_code} ({result.reason})")
    if result.exit_code != EXIT_DONE:
        if isinstance(document, dict) and document.get("error"):
            say(f"job error: {document['error']}")
        return EXIT_REFUSED if result.exit_code == EXIT_REFUSED else EXIT_FAILED
    if not node_result_ok(document, recording_id, task_sha256):
        say("exit 0 without a true result for this recording and task; not done")
        return EXIT_FAILED

    receipt_path = result.attempt_dir / "receipt.json"
    if not await_receipt_visible(receipt_path, clock=clock, sleep=sleep):
        say(f"job reported done but left no receipt at {receipt_path}; not done")
        return EXIT_FAILED
    try:
        receipt = validate_receipt(receipt_path, expected_task_sha256=task_sha256)
    except (OSError, ValueError) as exc:
        say(f"receipt rejected on ws1: {exc}; not done")
        return EXIT_FAILED
    if (
        receipt.get("recording_id") != recording_id
        or receipt.get("receipt_sha256") != document["receipt_sha256"]
    ):
        say("receipt differs from the result the job reported; not done")
        return EXIT_FAILED

    write_json_atomic(sentinel, {
        "schema": SENTINEL_SCHEMA,
        "workflow": WORKFLOW,
        "campaign_id": config.campaign_id,
        "step": STEP,
        "job_key": f"{WORKFLOW}:{config.campaign_id}:{recording_id}:{STEP}",
        "recording_id": recording_id,
        "task_path": str(config.task_path(recording_id)),
        "task_sha256": task_sha256,
        "receipt_path": str(receipt_path),
        "receipt_sha256": receipt["receipt_sha256"],
        "evidence_digest": f"sha256:{receipt['receipt_sha256']}",
        "attempt_dir": str(result.attempt_dir),
        "lsf_job_id": result.job_id,
        "deployment": str(config.lsf_repo),
        "deployment_commit": lsf_commit,
        "ops_deployment": str(config.ops_deployment),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "recorded_at": time.time(),
        "node_result": document,
    })
    say(f"done ({sentinel})")
    return EXIT_DONE


# --------------------------------------------------------------------------
# node-run: on the compute node. stdout is the result document and nothing else
# (fisheye.flow.lsf.job_script redirects it into result.json).


def node_scratch_base(environ: Mapping[str, str] = os.environ) -> Path:
    tmpdir = environ.get("TMPDIR")
    if tmpdir and Path(tmpdir).is_dir():
        return Path(tmpdir)
    user = environ.get("USER") or environ.get("LOGNAME")
    if user and Path("/scratch").is_dir():
        base = Path("/scratch") / user
        base.mkdir(exist_ok=True)
        return base
    raise RuntimeError("no node-local scratch: TMPDIR is not a directory and /scratch/$USER is unavailable")


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    """Route everything the chain prints (child processes too) to stderr."""

    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def node_run(
    task_json: Path,
    receipt_json: Path,
    *,
    environ: Mapping[str, str] = os.environ,
    scratch_base: Callable[..., Path] = node_scratch_base,
) -> tuple[int, dict[str, Any]]:
    """Run one sealed task; return the exit code and the result document."""

    from fisheye.shared.json_safety import write_json_atomic as write_receipt_atomic
    from fisheye.utils import materialize_provider_behavior_chain as chain

    document: dict[str, Any] = {
        "schema": NODE_RESULT_SCHEMA,
        "verdict": False,
        "recording_id": None,
        "task_json": str(task_json),
        "task_sha256": None,
        "receipt_json": str(receipt_json),
        "receipt_sha256": None,
        "hostname": socket.gethostname(),
        "lsf_job_id": environ.get("LSB_JOBID"),
        "stage_statuses": {},
    }
    scratch: Path | None = None
    code = EXIT_FAILED
    try:
        with _stdout_to_stderr():
            try:
                task = chain.load_task(task_json)
            except (OSError, ValueError) as exc:
                raise chain.ProviderBehaviorChainError(f"task file rejected: {exc}") from exc
            document["recording_id"] = task["recording_id"]
            document["task_sha256"] = task.get("task_sha256")
            if task.get("schema_version") not in SEALED_TASK_SCHEMA_VERSIONS:
                raise chain.ProviderBehaviorChainError(
                    "task schema_version must be one of "
                    f"{SEALED_TASK_SCHEMA_VERSIONS} (sealed)"
                )
            scratch = Path(tempfile.mkdtemp(
                prefix=f"palette_flow_pb_{environ.get('LSB_JOBID') or os.getpid()}_",
                dir=scratch_base(environ),
            ))
            # The chain must never open the Palette registry (a read-write
            # open would apply pending migrations to the live registry). Point
            # the registry at a path that must stay absent, and fail if any
            # code creates it.
            registry_guard = scratch / REGISTRY_GUARD_NAME
            chain_scratch = scratch / "chain"
            chain_scratch.mkdir()
            previous_registry = os.environ.get("PALETTE_REGISTRY_PATH")
            os.environ["PALETTE_REGISTRY_PATH"] = str(registry_guard)
            try:
                result = chain.materialize_chain(task, scratch_root=chain_scratch)
            finally:
                if previous_registry is None:
                    os.environ.pop("PALETTE_REGISTRY_PATH", None)
                else:
                    os.environ["PALETTE_REGISTRY_PATH"] = previous_registry
            if registry_guard.exists():
                raise RuntimeError(
                    "the chain opened a Palette registry; this workflow must not"
                )
            write_receipt_atomic(receipt_json, result)
            receipt = chain.validate_chain_receipt(
                receipt_json, expected_task_sha256=task["task_sha256"]
            )
        document["receipt_sha256"] = receipt["receipt_sha256"]
        document["stage_statuses"] = {
            name: stage.get("status") for name, stage in receipt["stages"].items()
        }
        document["verdict"] = True
        code = EXIT_DONE
    except chain.ProviderBehaviorChainError as exc:
        document["error"] = f"refused: {exc}"
        code = EXIT_REFUSED
    except Exception as exc:  # noqa: BLE001 - the job must always leave a result document
        traceback.print_exc(file=sys.stderr)
        document["error"] = f"{type(exc).__name__}: {exc}"
        code = EXIT_FAILED
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    return code, document


# --------------------------------------------------------------------------
# status: NFS only; never contacts a login node.


def status_rows(config: ProviderBehaviorFlowConfig) -> list[dict[str, Any]]:
    cache = BjobsCache(config.lsf_state_dir, min_interval_s=config.lsf.bjobs_min_interval_s,
                       query=lambda: None).read() or {}
    jobs = cache.get("jobs") or {}
    rows: list[dict[str, Any]] = []
    for recording_id in selected_recordings(config):
        row: dict[str, Any] = {"recording_id": recording_id, "state": "not started", "detail": ""}
        attempt = latest_attempt_dir(config.recording_dir(recording_id) / STEP)
        if sentinel_path(config, recording_id).is_file():
            row["state"] = "done"
        elif attempt is not None:
            try:
                job_id = json.loads((attempt / "submission.json").read_text())["job_id"]
            except (OSError, ValueError, KeyError):
                job_id = "?"
            if attachable(attempt):
                row["state"] = "running"
                row["detail"] = f"job {job_id} {jobs.get(str(job_id), '?')} {attempt.name}"
            else:
                code, document = read_exit(attempt)
                reason = (document or {}).get("error")
                if code is None:
                    reason = "LSF job ended without an exit record" if footer_present(attempt) \
                        else "attempt was never submitted"
                elif code == EXIT_DONE:
                    reason = reason or "job exited 0 but ws1 wrote no sentinel (receipt not accepted)"
                row["state"] = "failed"
                row["exit_code"] = code
                row["detail"] = f"exit {code}: {reason or 'no result document'} ({attempt})"
        rows.append(row)
    return rows


def _print_status(config: ProviderBehaviorFlowConfig) -> None:
    rows = status_rows(config)
    cache = BjobsCache(config.lsf_state_dir, min_interval_s=config.lsf.bjobs_min_interval_s,
                       query=lambda: None).read()
    if cache:
        age = int(time.time() - cache.get("fetched_at", 0))
        print(f"LSF state cache: {age}s old, ok={cache.get('ok')}")
    if not rows:
        print(f"no recordings selected (tasks_dir {config.tasks_dir})")
    for row in rows:
        print(f"{row['recording_id']:<48} {row['state']:<12} {row['detail']}")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    summary = ", ".join(f"{counts[state]} {state}" for state in
                        ("done", "running", "failed", "not started") if state in counts)
    print(f"{config.campaign_id}: {len(rows)} recordings: {summary or 'none'}")


# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fisheye.flow.provider_behavior")
    parser.add_argument("command", choices=("plan", "chain", "status", "controller", "node-run"))
    parser.add_argument("recording_id", nargs="?")
    parser.add_argument("--config", type=Path, help="runner config (every command but node-run)")
    parser.add_argument("--task-json", type=Path, help="node-run: the sealed task")
    parser.add_argument("--receipt-json", type=Path, help="node-run: where to write the receipt")
    args = parser.parse_args(argv)
    if args.command == "node-run":
        if not (args.task_json and args.receipt_json):
            parser.error("node-run needs --task-json and --receipt-json")
        code, document = node_run(args.task_json, args.receipt_json)
        print(json.dumps(document, indent=2, sort_keys=True))
        return code
    if not args.config:
        parser.error(f"{args.command} needs --config")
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
    if args.command == "status":
        try:
            _print_status(config)
        except PlanRefused as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        return EXIT_DONE
    if args.command == "plan":
        try:
            document = plan(config)
        except PlanRefused as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        print(json.dumps(document, indent=2, sort_keys=True))
        return EXIT_DONE
    if not args.recording_id:
        parser.error("chain needs a recording id")
    return chain_step(config, args.recording_id)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
