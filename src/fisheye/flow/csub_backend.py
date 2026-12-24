"""Submit one runner attempt through csub's broker instead of ``bsub`` over ssh.

csub (the client checkout named in the config) sends a structured job request
to a broker on the submit host. The broker submits the job as the user and runs it
in a sandbox that sees only the request's mounts, each at its own path, and no
home directory. This module is the whole of Palette's contact with it:

- ``submit`` makes one ``csub submit`` call per attempt. It never calls
  ``csub wait``: waiting stays in :func:`fisheye.flow.lsf.wait`, on NFS
  evidence.
- ``status_cache`` is the shared cache of :mod:`fisheye.flow.lsf`, filled by
  one ``csub status`` call for the whole session. That call reaches a login
  node, so it is made only for a job with no fresh NFS evidence and at most
  once per ``status_min_interval_s`` (5 minutes or more, the same floor as
  ``bjobs``) across every waiting step that shares the runner state folder.
- LSF's own output for a job is in the broker's state directory, not the
  attempt folder. The submission record names the file, and the footer check
  reads it there.

The csub client is run from a checkout pinned by commit; nothing is installed.
A csub submission can fail after the broker has already submitted the job (the
ssh call died, or timed out, or the broker reported an error after ``bsub`` had
accepted the job). Then nobody knows whether a job exists, and ``submit``
writes ``submission_unknown.json``. No new attempt is submitted until that is
settled. A job that started leaves its own folder in the attempt folder and
is adopted from it. Otherwise a session listing, fetched after the broker can
no longer be working, decides: a job whose working directory is that attempt
folder is adopted; none, with no job the broker lacks a record of and no trace
of a job in the attempt folder, means the attempt was never submitted.

Design: docs/design/2026-10-07-workflow-runner/addendum_2026-12-23_csub_backend.md.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

from fisheye.cluster.lsf.backend import shell_join
from fisheye.flow.config import CsubSettings, LsfSettings
from fisheye.flow.lsf import (
    ATTEMPT_PLACEHOLDER,
    ATTEMPT_SCHEMA,
    SUBMISSION_ABSENT_FILE,
    SUBMISSION_UNKNOWN_FILE,
    BjobsCache,
    ContainerSpec,
    Listing,
    _revalidate,
    write_json_atomic,
)

UNKNOWN_SCHEMA = "palette.flow.csub_submission_unknown.v1"
ABSENT_SCHEMA = "palette.flow.csub_submission_absent.v1"
EXIT_ENV_MISMATCH = 78
SUBMIT_TIMEOUT_S = 300
STATUS_TIMEOUT_S = 120
# csub client exit codes that mean the broker answered and submitted nothing:
# all three are raised before ``bsub``. Every other failure may have left a job
# (5, lsf_error, also covers a ``bsub`` that was accepted and then timed out or
# printed something the broker could not read; 8 a failure after ``bsub``).
REFUSED_CODES = {2: "invalid request", 3: "policy violation", 7: "broker misconfigured"}
# The broker's refusal when the session has too many pending jobs: not an
# error in the request, so it does not use up an attempt.
PENDING_LIMIT_TEXT = "pending jobs (limit"
# The broker cuts a job name to this length; the end of ours tells jobs apart.
MAX_JOB_NAME = 64
# What a job that started leaves in its attempt folder.
JOB_TRACES = ("heartbeat", "exit_code", "result.json", ".result.json.tmp", "payload.err")
# csub states for a job LSF still has. UNKNOWN (LSF forgot it and it recorded no
# exit code) is left out of the cache, so it is treated as "not listed".
LISTED_STATES = frozenset({"PEND", "RUN", "SUSP", "DONE", "EXIT"})

Runner = Callable[..., Any]
Clock = Callable[[], float]


# --------------------------------------------------------------------------
# The client call.


def client_environment(csub: CsubSettings) -> dict[str, str]:
    """The environment of a csub client call: our mounts and session, nothing inherited."""

    env = {key: value for key, value in os.environ.items()
           if not key.startswith("CSUB_") and key != "PYTHONPATH"}
    env["PYTHONPATH"] = str(csub.checkout / "src")
    env["CSUB_MOUNTS"] = ",".join(f"{path}:{mode}" for path, mode in csub.mounts)
    env["CSUB_SESSION"] = csub.session
    return env


def build_csub_runner(csub: CsubSettings, *, timeout_s: int) -> Runner:
    """Run ``csub --json <argv>`` from the pinned checkout with this interpreter."""

    def runner(argv: Sequence[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            # -P: the working directory is not put on the import path.
            [sys.executable, "-P", "-m", "csub.cli", "--json", *argv],
            cwd=cwd,
            env=client_environment(csub),
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )

    return runner


def _git(checkout: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(checkout), *args], text=True, capture_output=True,
                          timeout=60)


def checkout_problem(csub: CsubSettings, *, git: Runner | None = None) -> str | None:
    """Why the csub checkout is not the pinned client, or None."""

    git = git or _git
    head = git(csub.checkout, "rev-parse", "HEAD")
    if head.returncode != 0:
        return f"csub checkout is not a git checkout: {csub.checkout}"
    if head.stdout.strip() != csub.commit:
        return (f"csub checkout {csub.checkout} is at {head.stdout.strip()}, "
                f"not the pinned {csub.commit}")
    dirty = git(csub.checkout, "status", "--porcelain", "--", "src")
    if dirty.returncode != 0 or dirty.stdout.strip():
        return f"csub checkout has uncommitted changes under src: {csub.checkout}"
    return None


def git_dir_problem(csub: CsubSettings, remote_repo: Path) -> str | None:
    """A deployment that is a git worktree keeps its history elsewhere: that must be mounted too."""

    pointer = remote_repo / ".git"
    try:
        if not pointer.is_file():
            return None  # a directory: inside the deployment, which is checked itself
        text = pointer.read_text().strip()
    except OSError as exc:
        return f"the deployment's .git cannot be read: {exc}"
    if not text.startswith("gitdir: /"):
        return f"the deployment's .git does not name an absolute git directory: {pointer}"
    git_dir = Path(text[len("gitdir: "):])
    common = git_dir.parent.parent if git_dir.parent.name == "worktrees" else git_dir
    return csub.mount_problem("the deployment's git directory", common, "ro")


def preflight(
    *, attempt_dir: Path, remote_repo: Path, settings: LsfSettings, git: Runner | None = None,
) -> None:
    """Refuse, before anything is created, a submission the sandbox could not run."""

    csub = settings.csub
    if csub is None:
        raise RuntimeError("lsf.backend is 'csub' but there are no csub settings")
    problems = [
        checkout_problem(csub, git=git),
        csub.mount_problem("the attempt folder", attempt_dir, "rw"),
        csub.mount_problem("the deployment", remote_repo, "ro"),
        git_dir_problem(csub, remote_repo),
        csub.mount_problem("lsf.csub.python", csub.python, "ro"),
        csub.mount_problem("lsf.csub.env_identity", csub.env_identity, "ro"),
    ]
    if not csub.broker_jobs_dir.is_dir():
        problems.append(f"lsf.csub.broker_jobs_dir is not a directory ws1 can read: "
                        f"{csub.broker_jobs_dir}")
    if not (csub.python.is_file() and os.access(csub.python, os.X_OK)):
        problems.append(f"lsf.csub.python is not an executable file: {csub.python}")
    try:
        actual = hashlib.sha256(csub.env_identity.read_bytes()).hexdigest()
    except OSError as exc:
        problems.append(f"lsf.csub.env_identity cannot be read: {exc}")
    else:
        if actual != csub.env_identity_sha256:
            problems.append(f"environment identity {csub.env_identity} has sha256 {actual}, "
                            f"not the configured {csub.env_identity_sha256}")
    problems = [problem for problem in problems if problem]
    if problems:
        raise RuntimeError("csub submission refused: " + "; ".join(problems))


# --------------------------------------------------------------------------
# The job.


def job_script(
    *, remote_repo: Path, attempt_dir: Path, argv: Sequence[str], csub: CsubSettings,
) -> str:
    """The job inside csub's sandbox: same evidence on NFS as the ``bsub`` job.

    The sandbox has no home directory, so ``scripts/py`` is told which
    interpreter to run, and the Ultralytics and Matplotlib config directories
    go to the job's node scratch (csub sets ``TMPDIR`` with ``scratch``). The
    environment's identity file is hashed on the node and compared before
    anything runs (exit ``EXIT_ENV_MISMATCH`` when it differs).
    """

    a = shell_join([str(attempt_dir)])
    python = shell_join([str(csub.python)])
    python_dir = shell_join([str(csub.python.parent)])
    return f"""#!/usr/bin/env bash
set -uo pipefail
ATTEMPT={a}
publish_exit() {{
  printf '%s\\n' "$1" >"$ATTEMPT/.exit_code.tmp"
  mv -f "$ATTEMPT/.exit_code.tmp" "$ATTEMPT/exit_code"
  exit "$1"
}}
cd {shell_join([str(remote_repo)])} || exit 70
( exec </dev/null >/dev/null 2>&1; while :; do touch "$ATTEMPT/heartbeat"; sleep 60; done ) &
HEARTBEAT_PID=$!
trap 'pkill -P "$HEARTBEAT_PID" 2>/dev/null; kill "$HEARTBEAT_PID" 2>/dev/null' EXIT
if [ -z "${{TMPDIR:-}}" ] || [ ! -d "$TMPDIR" ]; then
  echo "the csub job has no node scratch (TMPDIR)" >"$ATTEMPT/payload.err"
  publish_exit 70
fi
EXPECTED={shell_join([csub.env_identity_sha256])}
actual="$(sha256sum {shell_join([str(csub.env_identity)])} | cut -d' ' -f1)"
if [ "$actual" != "$EXPECTED" ]; then
  echo "environment identity sha256 $actual does not match the configured $EXPECTED" \
    >"$ATTEMPT/payload.err"
  publish_exit {EXIT_ENV_MISMATCH}
fi
export PALETTE_PYTHON={python}
export PATH={python_dir}:"$PATH"
export YOLO_CONFIG_DIR="$TMPDIR/yolo" MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" || publish_exit 70
scripts/py {shell_join(list(argv))} >"$ATTEMPT/.result.json.tmp" 2>"$ATTEMPT/payload.err"
rc=$?
mv -f "$ATTEMPT/.result.json.tmp" "$ATTEMPT/result.json"
publish_exit "$rc"
"""


def csub_job_name(job_name: str) -> str:
    """The name sent to csub: the end of ours, which names the recording and the step.

    The broker cuts a name to 64 characters from the left, which would keep
    the shared prefix and lose what tells one job from another.
    """

    return job_name[-MAX_JOB_NAME:].lstrip("_.-") or "job"


def client_config_sha256() -> str | None:
    """The csub client's own settings (submit host, user, key path), for the record."""

    try:
        return hashlib.sha256((Path.home() / ".config" / "csub" / "client.toml").read_bytes()).hexdigest()
    except OSError:
        return None


def submit_argv(*, attempt_dir: Path, job_name: str, script: Path, settings: LsfSettings) -> list[str]:
    """The ``csub submit`` arguments for these settings (resources only; no raw bsub flags)."""

    assert settings.csub is not None
    argv = ["submit", "--name", csub_job_name(job_name), "--cpus", str(settings.ncores),
            "--mem", str(settings.mem_gb * 1024), "--walltime", str(settings.walltime_min),
            # Always: the job script puts its config directories on node scratch.
            "--scratch", "--cwd", str(attempt_dir), "--session", settings.csub.session]
    if settings.queue:
        argv += ["--queue", settings.queue]
    if settings.gpu_count:
        argv += ["--gpus", str(settings.gpu_count)]
    return argv + ["--", "bash", str(script)]


def _tail(text: Any) -> str:
    return str(text or "").strip()[-500:]


def submit(
    *,
    attempt_dir: Path,
    job_name: str,
    remote_repo: Path,
    argv: Sequence[str],
    settings: LsfSettings,
    csub_runner: Runner | None = None,
    clock: Clock = time.time,
    container: ContainerSpec | None = None,
    git: Runner | None = None,
) -> str:
    if container is not None:
        raise ValueError("a container step cannot run through csub: its sandbox has no Apptainer")
    csub = settings.csub
    preflight(attempt_dir=attempt_dir, remote_repo=remote_repo, settings=settings, git=git)
    assert csub is not None
    runner = csub_runner or build_csub_runner(csub, timeout_s=SUBMIT_TIMEOUT_S)
    attempt_dir.mkdir(parents=True, exist_ok=False)
    argv = [str(arg).replace(ATTEMPT_PLACEHOLDER, str(attempt_dir)) for arg in argv]
    script = attempt_dir / "job.sh"
    script.write_text(job_script(remote_repo=remote_repo, attempt_dir=attempt_dir, argv=argv,
                                 csub=csub))
    command = submit_argv(attempt_dir=attempt_dir, job_name=job_name, script=script,
                          settings=settings)
    submitted_at = clock()

    def unknown(why: str, returncode: int | None, stderr: str) -> RuntimeError:
        write_json_atomic(attempt_dir / SUBMISSION_UNKNOWN_FILE, {
            "schema": UNKNOWN_SCHEMA,
            "job_name": job_name,
            "attempted_at": submitted_at,
            # The broker may go on working after the call returns; settling counts from here.
            "returned_at": clock(),
            "session": csub.session,
            "remote_repo": str(remote_repo),
            "argv": list(argv),
            "command": list(command),
            "why": why,
            "returncode": returncode,
            "stderr": _tail(stderr),
        })
        return RuntimeError(
            f"csub submission outcome is unknown ({why}); no new attempt until the session "
            f"listing settles it: {attempt_dir}")

    try:
        completed = runner(command, cwd=attempt_dir)
    except subprocess.TimeoutExpired as exc:
        raise unknown(f"no answer within {SUBMIT_TIMEOUT_S}s", None, str(exc)) from exc
    returncode = getattr(completed, "returncode", 1)
    stdout, stderr = getattr(completed, "stdout", ""), getattr(completed, "stderr", "")
    if returncode in REFUSED_CODES:
        if returncode == 3 and PENDING_LIMIT_TEXT in str(stderr):
            # Nothing was submitted and nothing is wrong with the request: the
            # attempt is taken back, so waiting for room does not use one up.
            script.unlink()
            attempt_dir.rmdir()
            raise RuntimeError(f"csub session {csub.session} has no room for another pending "
                               f"job; try again later: {_tail(stderr)}")
        raise RuntimeError(f"csub refused the job ({REFUSED_CODES[returncode]}): {_tail(stderr)}")
    try:
        answer = json.loads(stdout)
    except ValueError:
        answer = None
    job_id = answer.get("job_id") if isinstance(answer, dict) else None
    if returncode != 0 or not isinstance(job_id, str) or not job_id.isdigit():
        raise unknown(f"csub exit {returncode} with no job id", returncode, stderr)
    write_json_atomic(attempt_dir / "submission.json",
                      _record(attempt_dir=attempt_dir, job_id=job_id, job_name=job_name,
                              submitted_at=submitted_at, remote_repo=remote_repo, argv=argv,
                              command=command, csub=csub, answer=answer))
    return job_id


def _record(
    *, attempt_dir: Path, job_id: str, job_name: str, submitted_at: float, remote_repo: Path | str,
    argv: Sequence[str], command: Sequence[str] | None, csub: CsubSettings,
    answer: dict[str, Any] | None, adopted: bool = False,
) -> dict[str, Any]:
    broker_job_dir = csub.broker_jobs_dir / job_id
    resolved = {key: (answer or {}).get(key)
                for key in ("queue", "slots", "walltime_min", "gpus", "sandbox", "session",
                            "cwd", "job_dir", "mounts")}
    return {
        "schema": ATTEMPT_SCHEMA,
        "backend": "csub",
        "job_id": job_id,
        "job_name": job_name,
        "submitted_at": submitted_at,
        "remote_repo": str(remote_repo),
        "argv": list(argv),
        "csub": {
            "command": list(command) if command is not None else None,
            "checkout": str(csub.checkout),
            "commit": csub.commit,
            "session": csub.session,
            "mounts": [{"path": path, "mode": mode} for path, mode in csub.mounts],
            "python": str(csub.python),
            "env_identity": str(csub.env_identity),
            "env_identity_sha256": csub.env_identity_sha256,
            "client_config_sha256": client_config_sha256(),
            "broker_job_dir": str(broker_job_dir),
            # What the broker resolved the request to (None for an adopted job).
            "resolved": resolved,
            **({"adopted": True} if adopted else {}),
        },
        # LSF's own output is in the broker's state, not the attempt folder.
        "lsf_out": str(broker_job_dir / "lsf.out"),
    }


# --------------------------------------------------------------------------
# Status: one session-wide call, cached and shared.


def interpret_status(completed: Any) -> Listing:
    """``csub --json status`` for the session, as a cache listing.

    The broker answers with the session's jobs or with an error, so an answer
    that parses is treated as complete. It can still be wrong about one job:
    the broker skips a ``bjobs`` row it cannot read, and a job with a record
    then shows as UNKNOWN. That is why an unlisted job is lost only after two
    listings.
    """

    if getattr(completed, "returncode", 1) != 0:
        return Listing(ok=False, complete=False, jobs={}, error=_tail(completed.stderr))
    try:
        entries = json.loads(completed.stdout)
    except ValueError as exc:
        return Listing(ok=False, complete=False, jobs={}, error=f"unreadable csub status: {exc}")
    jobs: dict[str, str] = {}
    cwds: dict[str, str | None] = {}
    if not isinstance(entries, list):
        return Listing(ok=False, complete=False, jobs={}, error="csub status is not a list")
    for entry in entries:
        if not isinstance(entry, dict) or not str(entry.get("job_id", "")).isdigit():
            return Listing(ok=False, complete=False, jobs={}, error="csub status entry has no job id")
        job_id = str(entry["job_id"])
        state = str(entry.get("state") or "").upper()
        if state in LISTED_STATES:
            jobs[job_id] = state
        cwds[job_id] = entry.get("cwd") if isinstance(entry.get("cwd"), str) else None
    return Listing(ok=True, complete=True, jobs=jobs, error=None, extra={"cwds": cwds})


def status_cache(
    state_dir: Path, settings: LsfSettings, *, clock: Clock = time.time, query: Runner | None = None,
) -> BjobsCache:
    csub = settings.csub
    if csub is None:
        raise RuntimeError("lsf.backend is 'csub' but there are no csub settings")
    if query is None:
        runner = build_csub_runner(csub, timeout_s=STATUS_TIMEOUT_S)

        def query() -> Any:
            return runner(["status"])

    return BjobsCache(state_dir, min_interval_s=csub.status_min_interval_s, query=query,
                      clock=clock, name=f"csub_{csub.session}", interpret=interpret_status,
                      carry=("cwds",))


# --------------------------------------------------------------------------
# A submission whose outcome is unknown.


def job_folders(attempt_dir: Path) -> list[str]:
    """The ids of the csub jobs that started in this attempt folder.

    csub's wrapper makes ``<cwd>/.csub/jobs/<job id>/`` when a job starts, so
    this is proof of a job that needs neither the broker nor LSF to remember it.
    """

    jobs_dir = attempt_dir / ".csub" / "jobs"
    _revalidate(attempt_dir)
    _revalidate(jobs_dir)
    try:
        return sorted(entry.name for entry in jobs_dir.iterdir()
                      if entry.is_dir() and entry.name.isdigit())
    except OSError:
        return []


def settle_unknown(
    attempt_dir: Path, *, settings: LsfSettings, cache: BjobsCache, clock: Clock = time.time,
) -> None:
    """Adopt the job that ran or runs in this attempt folder, or record that there is none.

    Raises ``RuntimeError`` while that cannot be told. "None" needs all of: a
    complete session listing fetched after the broker can no longer be
    working, in which no job has this folder as its working directory and
    every job has a broker record; and no trace of a job in the folder.
    """

    csub = settings.csub
    unknown = json.loads((attempt_dir / SUBMISSION_UNKNOWN_FILE).read_text())
    if settings.backend != "csub" or csub is None or csub.session != unknown.get("session"):
        raise RuntimeError(
            f"{attempt_dir} has a csub submission of unknown outcome in session "
            f"{unknown.get('session')!r}; these settings cannot settle it, so nothing is submitted")
    attempted_at = float(unknown["attempted_at"])

    def adopt(job_id: str, source: dict[str, Any]) -> None:
        write_json_atomic(attempt_dir / "submission.json",
                          _record(attempt_dir=attempt_dir, job_id=job_id,
                                  job_name=str(unknown.get("job_name")),
                                  submitted_at=attempted_at,
                                  remote_repo=str(unknown.get("remote_repo") or ""),
                                  argv=list(unknown.get("argv") or []),
                                  command=unknown.get("command"), csub=csub, answer=None,
                                  adopted=True)
                          | {"adopted_from": source})
        print(f"adopted csub job {job_id} for {attempt_dir}", file=sys.stderr)

    # A job that started is adopted from its own folder, whatever anyone remembers.
    started = job_folders(attempt_dir)
    if len(started) > 1:
        raise RuntimeError(f"csub jobs {started} all ran in {attempt_dir}; nothing is submitted")
    if started:
        adopt(started[0], {"job_folder": str(attempt_dir / ".csub" / "jobs" / started[0])})
        return
    traces = [name for name in JOB_TRACES if (attempt_dir / name).exists()]
    if traces:
        raise RuntimeError(
            f"{attempt_dir} has {traces} from a job but no csub job folder to name it; "
            "nothing is submitted until an operator looks")

    snapshot = cache.get() or {}
    jobs_at = snapshot.get("jobs_fetched_at")
    returned_at = float(unknown.get("returned_at") or attempted_at)
    if (
        snapshot.get("jobs_complete") is not True
        or not isinstance(jobs_at, (int, float))
        or jobs_at - returned_at < csub.settle_after_s
    ):
        raise RuntimeError(
            f"csub submission outcome of {attempt_dir} is still unknown (no complete session "
            f"listing from at least {csub.settle_after_s}s after the call returned: "
            f"{snapshot.get('error')}); nothing is submitted")
    cwds = snapshot.get("cwds") or {}
    # The broker records the working directory with symbolic links resolved.
    here = {str(attempt_dir), os.path.realpath(attempt_dir)}
    matches = sorted(job_id for job_id, cwd in cwds.items() if cwd in here)
    if len(matches) > 1:
        raise RuntimeError(f"csub jobs {matches} all run in {attempt_dir}; nothing is submitted")
    if matches:
        adopt(matches[0], {"listing_fetched_at": jobs_at})
        return
    # A job LSF has but the broker has no record of carries no working
    # directory, so it cannot be told from this attempt's. (The broker loses
    # the record when it is killed after ``bsub``, or reports an accepted
    # ``bsub`` as failed.) Its name is no help: LSF's is the broker's own form.
    strays = sorted(job_id for job_id, cwd in cwds.items() if cwd is None)
    if strays:
        raise RuntimeError(
            f"csub session {csub.session} lists job(s) {strays} with no broker record; one "
            f"could be this attempt's, so nothing is submitted until it starts (it is then "
            f"adopted from its job folder) or an operator looks: {attempt_dir}")
    write_json_atomic(attempt_dir / SUBMISSION_ABSENT_FILE, {
        "schema": ABSENT_SCHEMA,
        "session": csub.session,
        "listing_fetched_at": jobs_at,
        "settled_at": clock(),
        "jobs_listed": len(cwds),
    })
    print(f"csub never submitted {attempt_dir}; a new attempt may start", file=sys.stderr)


__all__ = [
    "ABSENT_SCHEMA",
    "EXIT_ENV_MISMATCH",
    "UNKNOWN_SCHEMA",
    "build_csub_runner",
    "checkout_problem",
    "client_config_sha256",
    "client_environment",
    "csub_job_name",
    "git_dir_problem",
    "interpret_status",
    "job_folders",
    "job_script",
    "preflight",
    "settle_unknown",
    "status_cache",
    "submit",
    "submit_argv",
]
