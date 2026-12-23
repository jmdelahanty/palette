"""Submit one LSF job over SSH, then wait on NFS evidence.

Snakemake runs only on ws1 (its env is not visible to compute nodes), so a
cluster step is a local rule that calls :func:`run_attempt`. Login-node
contact is limited to (docs/design/2026-10-07-workflow-runner §5.1):

- one ``bsub`` per attempt;
- a shared, flock-guarded ``bjobs`` cache refreshed at most once per
  ``bjobs_min_interval_s`` (>= 300 s) across every waiting step, consulted
  only for jobs with no fresh NFS evidence (pending, or silent).

A running job proves liveness by touching ``heartbeat`` on NFS; it reports
its result as ``result.json`` plus ``exit_code`` (both renamed into place).
An LSF output footer with no ``exit_code`` means the job died: failed.

A job can also die and leave nothing on NFS (killed while pending, or its
output never written). The scheduler listing is then the only evidence, and
the listing forgets a job after a while, so ``wait`` writes what it saw to
``lost.json`` in the attempt folder. A lost attempt is over: it is never
attached to again, and the next run starts a new numbered attempt. Because a
second job follows, absence from the listing counts only when two separate
complete listings (exit 0) both lack the job; an ended state counts at once.

A job reaches LSF by ``bsub`` over ssh (the default) or through csub's broker
(``lsf.backend: "csub"``, :mod:`fisheye.flow.csub_backend`). The backend
changes only how a job is submitted, where LSF's own output is read, and
which status call fills the shared cache; waiting and attaching are the same.

A step may run inside the Palette cluster image (``ContainerSpec``): the job
hashes the ``.sif`` on the node, records the digest beside the attempt, and
refuses (exit ``EXIT_IMAGE_MISMATCH``) before running anything when it differs
from the plan's. Without a container the job runs ``scripts/py`` in the
pinned checkout, exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

from fisheye.cluster.lsf.backend import (
    build_ssh_bsub_runner,
    parse_bsub_job_id,
    shell_join,
)
from fisheye.flow.config import LsfSettings

ATTEMPT_SCHEMA = "palette.flow.lsf_attempt.v1"
LOST_SCHEMA = "palette.flow.lsf_attempt_lost.v1"
LOST_FILE = "lost.json"
# A csub submission whose outcome ws1 never learned, and how it was settled.
SUBMISSION_UNKNOWN_FILE = "submission_unknown.json"
SUBMISSION_ABSENT_FILE = "submission_absent.json"
ATTEMPT_PLACEHOLDER = "{ATTEMPT}"
LSF_FOOTER = "Resource usage summary"
ENDED_STATES = frozenset({"DONE", "EXIT"})
LIVE_STATES = frozenset({"PEND", "RUN", "PSUSP", "USUSP", "SSUSP", "PROV", "WAIT"})
EXIT_LOST = 1
EXIT_IMAGE_MISMATCH = 78
IMAGE_SHA256_FILE = "image_sha256"
CONTAINER_SCRATCH = "/scratchtmp"
_SHA256_HEX = frozenset("0123456789abcdef")

Runner = Callable[..., Any]
Clock = Callable[[], float]


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json_atomic(path: Path, document: dict) -> None:
    _write_atomic(path, json.dumps(document, indent=2, sort_keys=True) + "\n")


# --------------------------------------------------------------------------
# Shared bjobs cache: the only place LSF state is queried.


def build_ssh_bjobs_runner(submit_host: str) -> Runner:
    """Run exactly ``bjobs -a -noheader -o 'jobid stat'`` on the submit host."""

    def runner() -> subprocess.CompletedProcess[str]:
        remote = shell_join(["bjobs", "-a", "-noheader", "-o", "jobid stat"])
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", submit_host, remote],
            text=True,
            capture_output=True,
            timeout=120,
        )

    return runner


def parse_bjobs(stdout: str) -> dict[str, str]:
    jobs: dict[str, str] = {}
    for line in stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].isdigit():
            jobs[fields[0]] = fields[1].upper()
    return jobs


@dataclass(frozen=True)
class Listing:
    """One scheduler status answer, as the cache stores it."""

    ok: bool
    # False when the answer may be cut short: its rows are real, a job it lacks proves nothing.
    complete: bool
    jobs: dict[str, str]
    error: str | None
    # Other per-job facts a backend caches with the states.
    extra: dict[str, Any] = field(default_factory=dict)


def interpret_bjobs(completed: Any) -> Listing:
    jobs = parse_bjobs(completed.stdout)
    ok = completed.returncode == 0 or bool(jobs)
    # A listing that came with a non-zero exit may be cut short (ssh dropped
    # part-way). The rows it has are real; a job it lacks proves nothing.
    return Listing(ok=ok, complete=completed.returncode == 0, jobs=jobs if ok else {},
                   error=None if ok else (completed.stderr or "").strip()[-500:])


class BjobsCache:
    """``<state_dir>/<name>_cache.json``, refreshed at most once per interval.

    The interval is enforced across processes: refresh happens under an
    exclusive flock and only when the cached ``fetched_at`` is older than the
    interval, so any number of waiting steps or status readers share one
    status call per interval. Each backend has its own cache file (``bjobs``
    by default), so two backends in one state directory never mix answers.
    """

    def __init__(
        self,
        state_dir: Path,
        *,
        min_interval_s: int,
        query: Runner,
        clock: Clock = time.time,
        name: str = "bjobs",
        interpret: Callable[[Any], Listing] = interpret_bjobs,
        carry: Sequence[str] = (),
    ) -> None:
        self.state_dir = Path(state_dir)
        self.min_interval_s = min_interval_s
        self.query = query
        self.clock = clock
        self.name = name
        self.interpret = interpret
        self.carry = tuple(carry)
        self.path = self.state_dir / f"{name}_cache.json"

    def read(self) -> dict[str, Any] | None:
        try:
            document = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None
        return document if isinstance(document, dict) else None

    def get(self, *, refresh: bool = True) -> dict[str, Any] | None:
        cached = self.read()
        if not refresh or not self._stale(cached):
            return cached
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self.state_dir / f"{self.name}.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            cached = self.read()  # another process may have refreshed meanwhile
            if not self._stale(cached):
                return cached
            attempted_at = self.clock()
            try:
                listing = self.interpret(self.query())
            except (OSError, subprocess.SubprocessError) as exc:
                listing = Listing(ok=False, complete=False, jobs={}, error=str(exc))
            ok = listing.ok
            # A failed query still consumes the interval: never retry-spam.
            document = {
                "fetched_at": attempted_at,
                "ok": ok,
                "error": listing.error,
                "jobs": listing.jobs if ok else (cached or {}).get("jobs", {}),
                "jobs_fetched_at": attempted_at if ok else (cached or {}).get("jobs_fetched_at"),
                "jobs_complete": listing.complete if ok else bool((cached or {}).get("jobs_complete")),
            }
            for key in self.carry:
                document[key] = listing.extra.get(key, {}) if ok else (cached or {}).get(key, {})
            write_json_atomic(self.path, document)
            return document

    def _stale(self, cached: dict[str, Any] | None) -> bool:
        if not cached or not isinstance(cached.get("fetched_at"), (int, float)):
            return True
        return self.clock() - cached["fetched_at"] >= self.min_interval_s


# --------------------------------------------------------------------------
# One attempt: job script, submission, wait.


@dataclass(frozen=True)
class ContainerSpec:
    """Run the step's ``scripts/py`` inside an Apptainer image, pinned by sha256.

    ``binds`` are host paths mounted at the same path; job scratch
    (``/scratch/$USER/palette-<jobid>``) is mounted at ``/scratchtmp`` and
    holds the Ultralytics and Matplotlib config directories, so nothing writes
    to the read-only image or reaches for the network config in ``$HOME``.
    """

    sif_path: Path
    sif_sha256: str
    binds: tuple[str, ...] = ("/groups/johnson",)
    env: tuple[tuple[str, str], ...] = ()
    repo_in_image: str = "/opt/palette"

    def __post_init__(self) -> None:
        if not Path(self.sif_path).is_absolute():
            raise ValueError(f"sif_path must be absolute: {self.sif_path}")
        if len(self.sif_sha256) != 64 or not set(self.sif_sha256) <= _SHA256_HEX:
            raise ValueError("sif_sha256 must be 64 lowercase hex characters")
        for bind in self.binds:
            if not bind.startswith("/") or ":" in bind or "," in bind:
                raise ValueError(f"bind must be an absolute host path: {bind!r}")
        for key, value in self.env:
            if not key.isidentifier() or "," in value:
                raise ValueError(f"unusable container env entry {key!r}")


@dataclass(frozen=True)
class AttemptResult:
    attempt_dir: Path
    job_id: str | None
    exit_code: int
    document: dict | None
    reason: str


def job_script(
    *,
    remote_repo: Path,
    attempt_dir: Path,
    argv: Sequence[str],
    container: ContainerSpec | None = None,
) -> str:
    """The LSF job: heartbeat on NFS, run ``scripts/py <argv>``, publish result."""

    if container is not None:
        return _container_job_script(attempt_dir=attempt_dir, argv=argv, container=container)
    a = shell_join([str(attempt_dir)])
    return f"""#!/usr/bin/env bash
set -uo pipefail
ATTEMPT={a}
cd {shell_join([str(remote_repo)])} || exit 70
( exec </dev/null >/dev/null 2>&1; while :; do touch "$ATTEMPT/heartbeat"; sleep 60; done ) &
HEARTBEAT_PID=$!
trap 'pkill -P "$HEARTBEAT_PID" 2>/dev/null; kill "$HEARTBEAT_PID" 2>/dev/null' EXIT
scripts/py {shell_join(list(argv))} >"$ATTEMPT/.result.json.tmp" 2>"$ATTEMPT/payload.err"
rc=$?
mv -f "$ATTEMPT/.result.json.tmp" "$ATTEMPT/result.json"
printf '%s\\n' "$rc" >"$ATTEMPT/.exit_code.tmp"
mv -f "$ATTEMPT/.exit_code.tmp" "$ATTEMPT/exit_code"
exit "$rc"
"""


def _container_job_script(*, attempt_dir: Path, argv: Sequence[str], container: ContainerSpec) -> str:
    a = shell_join([str(attempt_dir)])
    sif = shell_join([str(container.sif_path)])
    expect = shell_join([container.sif_sha256])
    env = ",".join(
        [f"YOLO_CONFIG_DIR={CONTAINER_SCRATCH}/yolo", f"MPLCONFIGDIR={CONTAINER_SCRATCH}/mpl"]
        + [f"{key}={value}" for key, value in container.env]
    )
    binds = " ".join(f"-B {shell_join([bind])}" for bind in container.binds)
    py = shell_join([f"{container.repo_in_image}/scripts/py"])
    return f"""#!/usr/bin/env bash
set -uo pipefail
ATTEMPT={a}
SIF={sif}
EXPECTED_SIF_SHA256={expect}
cd "$ATTEMPT" || exit 70
( exec </dev/null >/dev/null 2>&1; while :; do touch "$ATTEMPT/heartbeat"; sleep 60; done ) &
HEARTBEAT_PID=$!
SCRATCH="/scratch/$USER/palette-${{LSB_JOBID:-$$}}"
trap 'pkill -P "$HEARTBEAT_PID" 2>/dev/null; kill "$HEARTBEAT_PID" 2>/dev/null; rm -rf "$SCRATCH"' EXIT
publish_exit() {{
  printf '%s\\n' "$1" >"$ATTEMPT/.exit_code.tmp"
  mv -f "$ATTEMPT/.exit_code.tmp" "$ATTEMPT/exit_code"
  exit "$1"
}}
actual="$(sha256sum "$SIF" | cut -d' ' -f1)"
printf '%s\\n' "$actual" >"$ATTEMPT/.{IMAGE_SHA256_FILE}.tmp"
mv -f "$ATTEMPT/.{IMAGE_SHA256_FILE}.tmp" "$ATTEMPT/{IMAGE_SHA256_FILE}"
if [ "$actual" != "$EXPECTED_SIF_SHA256" ]; then
  echo "image sha256 $actual does not match the plan's $EXPECTED_SIF_SHA256: $SIF" >"$ATTEMPT/payload.err"
  publish_exit {EXIT_IMAGE_MISMATCH}
fi
mkdir -p "$SCRATCH/yolo" "$SCRATCH/mpl" || publish_exit 70
apptainer exec --nv --cleanenv --no-home {binds} -B "$SCRATCH":{CONTAINER_SCRATCH} \\
  --pwd {shell_join([container.repo_in_image])} \\
  --env {shell_join([env])},PALETTE_IMAGE_SHA256="$actual" \\
  "$SIF" {py} {shell_join(list(argv))} >"$ATTEMPT/.result.json.tmp" 2>"$ATTEMPT/payload.err"
rc=$?
mv -f "$ATTEMPT/.result.json.tmp" "$ATTEMPT/result.json"
publish_exit "$rc"
"""


def next_attempt_dir(step_dir: Path) -> Path:
    numbers = [
        int(path.name.split("-", 1)[1])
        for path in step_dir.glob("attempt-*")
        if path.name.split("-", 1)[1].isdigit()
    ]
    return step_dir / f"attempt-{max(numbers, default=0) + 1}"


def latest_attempt_dir(step_dir: Path) -> Path | None:
    candidates = [
        path for path in step_dir.glob("attempt-*") if path.name.split("-", 1)[1].isdigit()
    ]
    return max(candidates, key=lambda p: int(p.name.split("-", 1)[1]), default=None)


def _revalidate(directory: Path) -> None:
    """Open the directory so the NFS client revalidates it.

    ws1 caches negative lookups for up to about a minute, so a file a cluster
    node just created can look missing to a plain stat. Listing the parent
    refreshes it (found by the synthetic intake trial, 2026-10-09).
    """

    try:
        os.listdir(directory)
    except OSError:
        pass


def read_exit(attempt_dir: Path) -> tuple[int | None, dict | None]:
    _revalidate(attempt_dir)
    try:
        code = int((attempt_dir / "exit_code").read_text().strip())
    except (OSError, ValueError):
        return None, None
    try:
        document = json.loads((attempt_dir / "result.json").read_text())
    except (OSError, ValueError):
        document = None
    return code, document if isinstance(document, dict) else None


def lsf_out_path(attempt_dir: Path) -> Path:
    """Where LSF wrote its own output for this attempt.

    ``bsub`` writes it into the attempt folder. csub's broker keeps it in its
    own state directory, and the submission record names that file.
    """

    try:
        recorded = json.loads((attempt_dir / "submission.json").read_text()).get("lsf_out")
    except (OSError, ValueError, AttributeError):
        recorded = None
    if isinstance(recorded, str) and recorded.startswith("/"):
        return Path(recorded)
    return attempt_dir / "lsf.out"


def footer_present(attempt_dir: Path) -> bool:
    path = lsf_out_path(attempt_dir)
    if path.parent != attempt_dir:
        _revalidate(path.parent)
    try:
        return LSF_FOOTER in path.read_text(errors="replace")
    except OSError:
        return False


def read_lost(attempt_dir: Path) -> dict | None:
    """The record ``wait`` left when the scheduler showed the job was gone."""

    try:
        document = json.loads((attempt_dir / LOST_FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict) or document.get("schema") != LOST_SCHEMA:
        return None
    return document


def _record_lost(
    attempt_dir: Path,
    *,
    job_id: str,
    reason: str,
    lsf_state: str | None,
    snapshot: dict[str, Any] | None,
    now: float,
) -> AttemptResult:
    """Make a scheduler-only loss durable, so a later run does not attach to it."""

    write_json_atomic(attempt_dir / LOST_FILE, {
        "schema": LOST_SCHEMA,
        "job_id": job_id,
        "reason": reason,
        # None: the listing no longer had the job.
        "lsf_state": lsf_state,
        "jobs_fetched_at": (snapshot or {}).get("jobs_fetched_at"),
        "recorded_at": now,
    })
    return AttemptResult(attempt_dir, job_id, EXIT_LOST, None, reason)


def submit(
    *,
    attempt_dir: Path,
    job_name: str,
    remote_repo: Path,
    argv: Sequence[str],
    settings: LsfSettings,
    bsub_runner: Runner,
    clock: Clock = time.time,
    container: ContainerSpec | None = None,
) -> str:
    if settings.backend == "csub":
        from fisheye.flow import csub_backend

        return csub_backend.submit(
            attempt_dir=attempt_dir, job_name=job_name, remote_repo=remote_repo, argv=argv,
            settings=settings, csub_runner=bsub_runner, clock=clock, container=container)
    attempt_dir.mkdir(parents=True, exist_ok=False)
    # ``{ATTEMPT}`` in argv names this attempt's directory (e.g. a fresh run dir).
    argv = [str(arg).replace(ATTEMPT_PLACEHOLDER, str(attempt_dir)) for arg in argv]
    script = attempt_dir / "job.sh"
    script.write_text(job_script(remote_repo=remote_repo, attempt_dir=attempt_dir, argv=argv,
                                 container=container))
    command = ["bsub", "-J", job_name, "-n", str(settings.ncores), "-W", settings.walltime,
               "-R", f"rusage[mem={settings.mem_gb}G]",
               "-oo", str(attempt_dir / "lsf.out"), "-eo", str(attempt_dir / "lsf.err")]
    if settings.queue:
        command += ["-q", settings.queue]
    if settings.gpu:
        command += ["-gpu", settings.gpu]
    command += ["bash", str(script)]
    submitted_at = clock()
    completed = bsub_runner(command, cwd=attempt_dir)
    stdout, stderr = getattr(completed, "stdout", ""), getattr(completed, "stderr", "")
    if getattr(completed, "returncode", 1) != 0:
        raise RuntimeError(f"bsub failed ({completed.returncode}): {stderr.strip()[-500:]}")
    job_id = parse_bsub_job_id(stdout, stderr)
    write_json_atomic(attempt_dir / "submission.json", {
        "schema": ATTEMPT_SCHEMA,
        "job_id": job_id,
        "job_name": job_name,
        "submitted_at": submitted_at,
        "remote_repo": str(remote_repo),
        "argv": list(argv),
        "bsub": command,
        **({"container": {"sif_path": str(container.sif_path), "sif_sha256": container.sif_sha256,
                          "binds": list(container.binds)}} if container is not None else {}),
    })
    return job_id


def wait(
    attempt_dir: Path,
    *,
    settings: LsfSettings,
    cache: BjobsCache,
    clock: Clock = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> AttemptResult:
    submission = json.loads((attempt_dir / "submission.json").read_text())
    job_id = str(submission["job_id"])
    submitted_at = float(submission["submitted_at"])
    ended_seen_at: float | None = None
    # The first complete listing that lacked the job: its ``jobs_fetched_at``,
    # and when this wait saw it.
    missing_listing_at: float | None = None
    missing_seen_at: float | None = None
    while True:
        code, document = read_exit(attempt_dir)
        if code is not None:
            return AttemptResult(attempt_dir, job_id, code, document, "job reported")
        if footer_present(attempt_dir):
            return AttemptResult(attempt_dir, job_id, EXIT_LOST, None,
                                 "LSF job ended without an exit record (killed or crashed)")
        lost = read_lost(attempt_dir)
        if lost is not None:
            return AttemptResult(attempt_dir, job_id, EXIT_LOST, None,
                                 str(lost.get("reason") or "attempt was recorded as lost"))
        now = clock()
        in_grace = False
        if not _heartbeat_fresh(attempt_dir, now, settings.heartbeat_stale_s):
            snapshot = cache.get()
            state = ((snapshot or {}).get("jobs") or {}).get(job_id)
            jobs_at = (snapshot or {}).get("jobs_fetched_at")
            if state in ENDED_STATES:
                # Output files can trail the scheduler over NFS: one grace poll.
                in_grace = True
                if ended_seen_at is None:
                    ended_seen_at = now
                elif now - ended_seen_at >= settings.poll_s:
                    return _record_lost(
                        attempt_dir, job_id=job_id, lsf_state=state, snapshot=snapshot, now=now,
                        reason=f"LSF reports {state} but no exit record appeared")
            elif state is not None:
                missing_listing_at = missing_seen_at = None
            elif (
                (snapshot or {}).get("jobs_complete") is True
                and isinstance(jobs_at, (int, float))
                and jobs_at - submitted_at > settings.scheduler_min_interval_s
            ):
                # Absence is weaker evidence than an ended state, and a loss
                # leads to a second job: it takes two separate complete
                # listings, with the job in neither.
                if missing_listing_at is None:
                    missing_listing_at, missing_seen_at = jobs_at, now
                elif jobs_at > missing_listing_at:
                    return _record_lost(
                        attempt_dir, job_id=job_id, lsf_state=None, snapshot=snapshot, now=now,
                        reason="LSF no longer knows the job and it left no evidence")
            # Waiting for the second listing is bounded: two refresh intervals
            # cover one failed query.
            if missing_seen_at is not None and (
                now - missing_seen_at <= 2 * settings.scheduler_min_interval_s + settings.poll_s
            ):
                in_grace = True
        else:
            missing_listing_at = missing_seen_at = None
        # The time limit is not a loss: the job may still run, so nothing is
        # recorded and a later run attaches again. It comes after the scheduler
        # check, and never cuts short the grace poll or the wait for a second
        # listing, so that an attempt that is past the limit and dead is still
        # found and recorded.
        if not in_grace and now - submitted_at > settings.max_wait_s:
            return AttemptResult(attempt_dir, job_id, EXIT_LOST, None,
                                 f"stopped waiting after {settings.max_wait_s}s (job may still run)")
        sleep(settings.poll_s)


def _heartbeat_fresh(attempt_dir: Path, now: float, stale_s: int) -> bool:
    try:
        return now - (attempt_dir / "heartbeat").stat().st_mtime < stale_s
    except OSError:
        return False


def attachable(attempt_dir: Path | None) -> bool:
    """A submitted attempt with no exit record, LSF footer or loss record: wait on it."""

    if attempt_dir is None or not (attempt_dir / "submission.json").is_file():
        return False
    code, _ = read_exit(attempt_dir)
    return code is None and not footer_present(attempt_dir) and read_lost(attempt_dir) is None


def unfinished_reason(attempt_dir: Path) -> str:
    """Why an attempt that is not attachable has no exit record (for status)."""

    if footer_present(attempt_dir):
        return "LSF job ended without an exit record"
    lost = read_lost(attempt_dir)
    if lost is not None:
        return str(lost.get("reason") or "attempt was recorded as lost")
    if submission_unresolved(attempt_dir):
        return "csub submission outcome is unknown; not resubmitted until the listing settles it"
    return "attempt was never submitted"


def submission_unresolved(attempt_dir: Path | None) -> bool:
    """A csub submission that may or may not have reached LSF, not yet settled."""

    return (
        attempt_dir is not None
        and (attempt_dir / SUBMISSION_UNKNOWN_FILE).is_file()
        and not (attempt_dir / "submission.json").is_file()
        and not (attempt_dir / SUBMISSION_ABSENT_FILE).is_file()
    )


def settle_unknown_submission(
    attempt_dir: Path | None, *, settings: LsfSettings, cache: BjobsCache, clock: Clock = time.time,
) -> None:
    """Adopt the job of an unknown submission, or record that there is none.

    Raises ``RuntimeError`` while the listing cannot settle it: a second job
    must never be submitted for an attempt that may already have one.
    """

    if submission_unresolved(attempt_dir):
        from fisheye.flow import csub_backend

        csub_backend.settle_unknown(attempt_dir, settings=settings, cache=cache, clock=clock)


def scheduler_cache(state_dir: Path, settings: LsfSettings, *, clock: Clock = time.time) -> BjobsCache:
    """The shared status cache for these settings' backend."""

    if settings.backend == "csub":
        from fisheye.flow import csub_backend

        return csub_backend.status_cache(state_dir, settings, clock=clock)
    return BjobsCache(state_dir, min_interval_s=settings.bjobs_min_interval_s,
                      query=build_ssh_bjobs_runner(settings.submit_host), clock=clock)


def run_attempt(
    step_dir: Path,
    *,
    job_name: str,
    remote_repo: Path,
    argv: Sequence[str],
    settings: LsfSettings,
    cache: BjobsCache,
    bsub_runner: Runner | None = None,
    clock: Clock = time.time,
    sleep: Callable[[float], None] = time.sleep,
    container: ContainerSpec | None = None,
) -> AttemptResult:
    """Attach to a live earlier attempt, or submit a new one; then wait."""

    step_dir.mkdir(parents=True, exist_ok=True)
    latest = latest_attempt_dir(step_dir)
    settle_unknown_submission(latest, settings=settings, cache=cache, clock=clock)
    if attachable(latest):
        print(f"attaching to {latest}", file=sys.stderr)
        attempt_dir = latest
    else:
        attempt_dir = next_attempt_dir(step_dir)
        # With csub, ``bsub_runner`` stands in for the csub client call (tests).
        runner = bsub_runner
        if runner is None and settings.backend != "csub":
            runner = build_ssh_bsub_runner(settings.submit_host)
        job_id = submit(attempt_dir=attempt_dir, job_name=job_name, remote_repo=remote_repo,
                        argv=argv, settings=settings, bsub_runner=runner, clock=clock,
                        container=container)
        print(f"submitted LSF job {job_id} ({attempt_dir})", file=sys.stderr)
    return wait(attempt_dir, settings=settings, cache=cache, clock=clock, sleep=sleep)


__all__ = [
    "ATTEMPT_PLACEHOLDER",
    "AttemptResult",
    "BjobsCache",
    "ContainerSpec",
    "EXIT_IMAGE_MISMATCH",
    "IMAGE_SHA256_FILE",
    "LOST_FILE",
    "LOST_SCHEMA",
    "Listing",
    "SUBMISSION_ABSENT_FILE",
    "SUBMISSION_UNKNOWN_FILE",
    "attachable",
    "build_ssh_bjobs_runner",
    "interpret_bjobs",
    "job_script",
    "latest_attempt_dir",
    "lsf_out_path",
    "parse_bjobs",
    "read_lost",
    "run_attempt",
    "scheduler_cache",
    "settle_unknown_submission",
    "submission_unresolved",
    "submit",
    "unfinished_reason",
    "wait",
    "write_json_atomic",
]
