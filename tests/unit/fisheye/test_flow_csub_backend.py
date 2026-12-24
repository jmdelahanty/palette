"""flow.csub_backend: csub as an optional way to submit a runner attempt; bsub unchanged."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from fisheye.flow import chain as flow_chain
from fisheye.flow import csub_backend
from fisheye.flow import probes
from fisheye.flow import training as flow_training
from fisheye.flow.config import FlowConfigError, parse_config, parse_lsf_settings
from fisheye.flow.lsf import (
    SUBMISSION_ABSENT_FILE,
    SUBMISSION_UNKNOWN_FILE,
    BjobsCache,
    ContainerSpec,
    attachable,
    read_lost,
    run_attempt,
    scheduler_cache,
    submission_unresolved,
    submit,
    unfinished_reason,
    wait,
)

COMMIT = "e" * 40
IDENTITY = '{"env": "palette", "lock_sha256": "271f"}\n'
FOOTER = "TERM_OWNER: job killed by owner.\nResource usage summary:\n"


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _csub_raw(tmp_path: Path, **overrides) -> dict:
    raw = {
        "checkout": str(tmp_path / "csub"),
        "commit": COMMIT,
        "session": "palette-toy",
        "broker_jobs_dir": str(tmp_path / "broker" / "jobs"),
        "mounts": [
            {"path": str(tmp_path / "flow"), "mode": "rw"},
            {"path": str(tmp_path / "stores"), "mode": "rw"},
            {"path": str(tmp_path / "lsf-repo"), "mode": "ro"},
            {"path": str(tmp_path / "env"), "mode": "ro"},
        ],
        "python": str(tmp_path / "env" / "bin" / "python"),
        "env_identity": str(tmp_path / "env" / "IDENTITY.json"),
        "env_identity_sha256": hashlib.sha256(IDENTITY.encode()).hexdigest(),
    }
    raw.update(overrides)
    return raw


def _lsf_raw(tmp_path: Path, csub: dict | None = None, **overrides) -> dict:
    raw = {"backend": "csub", "csub": csub or _csub_raw(tmp_path), "poll_s": 60}
    raw.update(overrides)
    return raw


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The folders a csub submission checks, and a csub checkout at the pinned commit."""

    for name in ("flow", "stores", "broker/jobs", "env/bin", "lsf-repo/scripts", "csub/src"):
        (tmp_path / name).mkdir(parents=True)
    python = tmp_path / "env" / "bin" / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    (tmp_path / "env" / "IDENTITY.json").write_text(IDENTITY)
    (tmp_path / "home" / ".config" / "csub").mkdir(parents=True)
    (tmp_path / "home" / ".config" / "csub" / "client.toml").write_text('ssh_host = "login1"\n')
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    state = {"commit": COMMIT, "dirty": ""}

    def git(checkout, *args):
        assert Path(checkout) == tmp_path / "csub"
        if args == ("rev-parse", "HEAD"):
            return _completed(stdout=state["commit"] + "\n")
        assert args == ("status", "--porcelain", "--", "src"), args
        return _completed(stdout=state["dirty"])

    monkeypatch.setattr(csub_backend, "_git", git)
    return state


@pytest.fixture
def settings(tmp_path, world):
    return parse_lsf_settings(_lsf_raw(tmp_path, queue="gpu_l4", gpu="num=1", ncores=4,
                                       mem_gb=32, walltime="1:30"))


def _answer(job_id="4242", **extra) -> str:
    return json.dumps({"job_id": job_id, "queue": "gpu_l4", "slots": 4, "walltime_min": 90,
                       "gpus": 1, "sandbox": "bwrap", "session": "palette-toy", **extra})


def _client(responses):
    """A csub client stand-in: each call gets the next response (the last one repeats)."""

    calls = []

    def runner(argv, cwd=None):
        calls.append((list(argv), cwd))
        response = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(response, BaseException):
            raise response
        return response

    return runner, calls


def _status(tmp_path, clock, settings, listings):
    """The session status cache with a stand-in query (the last listing repeats)."""

    served = []

    def query():
        served.append(listings[min(len(served), len(listings) - 1)])
        return served[-1]

    return csub_backend.status_cache(tmp_path / "flow" / "lsf", settings, clock=clock,
                                     query=query), served


def _listing(*entries) -> subprocess.CompletedProcess:
    return _completed(stdout=json.dumps([
        {"job_id": job_id, "state": state, "cwd": cwd, "name": name}
        for job_id, state, cwd, name in entries
    ]))


# --- config --------------------------------------------------------------------


def test_bsub_is_the_default_and_its_settings_are_as_before(tmp_path):
    settings = parse_lsf_settings({"submit_host": "login1-citrus-poller"})
    assert settings.backend == "bsub" and settings.csub is None
    assert settings.scheduler_min_interval_s == settings.bjobs_min_interval_s == 300
    with pytest.raises(FlowConfigError, match="only read with lsf.backend 'csub'"):
        parse_lsf_settings({"submit_host": "h", "csub": _csub_raw(tmp_path)})
    with pytest.raises(FlowConfigError, match="lsf.backend must be one of"):
        parse_lsf_settings({"submit_host": "h", "backend": "slurm"})


def test_csub_settings_parse_and_convert_the_shared_resources(tmp_path, settings):
    assert settings.backend == "csub" and settings.submit_host == ""
    assert settings.walltime_min == 90 and settings.gpu_count == 1
    # The login-node budget is the same for both backends: one call per 5 minutes.
    assert settings.scheduler_min_interval_s == settings.bjobs_min_interval_s == 300
    assert settings.csub.mount_of(tmp_path / "flow" / "x" / "attempt-1") == (str(tmp_path / "flow"), "rw")
    assert settings.csub.mount_of(tmp_path / "flowers") is None


@pytest.mark.parametrize("change, message", [
    ({"commit": "abc"}, "commit must be 40 lowercase hex"),
    ({"session": "a b"}, "session must be"),
    ({"mounts": []}, "mounts must be a non-empty list"),
    ({"mounts": [{"path": "relative", "mode": "rw"}]}, "absolute path"),
    ({"mounts": [{"path": "/a/b", "mode": "rwx"}]}, "mode must be 'ro' or 'rw'"),
    ({"mounts": [{"path": "/a:b", "mode": "ro"}]}, "must not contain ':' or ','"),
    ({"mounts": [{"path": "/a/../b", "mode": "ro"}]}, "plain absolute path"),
    ({"status_min_interval_s": 30}, "must be an integer >= 300"),
    ({"status_min_interval_s": 299}, "must be an integer >= 300"),
    ({"settle_after_s": 60}, "must be an integer >= 300"),
    ({"env_identity_sha256": "0" * 63}, "64 lowercase hex"),
    ({"extra": 1}, "unknown keys"),
])
def test_csub_settings_refusals(tmp_path, change, message):
    with pytest.raises(FlowConfigError, match=message):
        parse_lsf_settings(_lsf_raw(tmp_path, _csub_raw(tmp_path, **change)))


def test_mounts_never_nest_so_one_mount_cannot_hold_code_and_output(tmp_path):
    mounts = [{"path": str(tmp_path), "mode": "rw"}, {"path": str(tmp_path / "env"), "mode": "ro"}]
    with pytest.raises(FlowConfigError, match="must not nest or repeat"):
        parse_lsf_settings(_lsf_raw(tmp_path, _csub_raw(tmp_path, mounts=mounts)))
    # The whole root as the only mount: the interpreter would be writable.
    with pytest.raises(FlowConfigError, match="python must be on a read-only csub mount"):
        parse_lsf_settings(_lsf_raw(tmp_path, _csub_raw(
            tmp_path, mounts=[{"path": str(tmp_path), "mode": "rw"}])))


def test_csub_resource_forms_that_do_not_convert_are_refused(tmp_path):
    with pytest.raises(FlowConfigError, match="needs lsf.queue"):
        parse_lsf_settings(_lsf_raw(tmp_path, gpu="num=1"))
    with pytest.raises(FlowConfigError, match="has no csub form"):
        parse_lsf_settings(_lsf_raw(tmp_path, gpu="num=1:mode=exclusive_process", queue="gpu_l4"))
    with pytest.raises(FlowConfigError, match="needs an 'lsf.csub' object"):
        parse_lsf_settings({"backend": "csub"})


def test_intake_and_training_stay_on_bsub(tmp_path):
    intake = {
        "schema": "palette.flow.intake_config.v1",
        "flow_root": str(tmp_path / "flow"),
        "staging_dir": str(tmp_path / "staging"),
        "destination_root": str(tmp_path / "recordings"),
        "registry": str(tmp_path / "registry.sqlite"),
        "registrar_config": str(tmp_path / "registrar.json"),
        "ops_deployment": str(tmp_path / "deployments" / "ops-current"),
        "deployments_root": str(tmp_path / "deployments"),
        "lsf_repo": str(tmp_path / "lsf-repo"),
        "lsf": _lsf_raw(tmp_path),
    }
    with pytest.raises(FlowConfigError, match="intake runs on lsf.backend 'bsub' only"):
        parse_config(intake)
    training = {
        "schema": flow_training.CONFIG_SCHEMA,
        "flow_root": str(tmp_path / "durable" / "flow"),
        "registry": str(tmp_path / "registry.sqlite"),
        "backup_dir": str(tmp_path / "backups"),
        "ops_deployment": str(tmp_path / "ops"),
        "models_root": str(tmp_path / "durable" / "models"),
        "durable_root": str(tmp_path / "durable"),
        "lsf": _lsf_raw(tmp_path, gpu="num=1", queue="gpu_l4"),
    }
    with pytest.raises(FlowConfigError, match="training runs on lsf.backend 'bsub' only"):
        flow_training.parse_training_config(training)


# --- submit ----------------------------------------------------------------------


def test_submit_sends_a_structured_request_and_records_what_was_asked(tmp_path, settings):
    clock = Clock()
    attempt = tmp_path / "flow" / "step" / "attempt-1"
    runner, calls = _client([_completed(stdout=_answer(mounts=[{"path": "/x", "mode": "ro"}]))])
    job_id = submit(attempt_dir=attempt, job_name="palette_flow_toy", remote_repo=tmp_path / "lsf-repo",
                    argv=["-m", "toy", "--log", "{ATTEMPT}/toy.log"], settings=settings,
                    bsub_runner=runner, clock=clock)

    assert job_id == "4242"
    argv, cwd = calls[0]
    assert cwd == attempt
    assert argv == ["submit", "--name", "palette_flow_toy", "--cpus", "4", "--mem", "32768",
                    "--walltime", "90", "--scratch", "--cwd", str(attempt),
                    "--session", "palette-toy", "--queue", "gpu_l4", "--gpus", "1",
                    "--", "bash", str(attempt / "job.sh")]
    record = json.loads((attempt / "submission.json").read_text())
    assert record["backend"] == "csub" and record["job_id"] == "4242"
    assert record["argv"] == ["-m", "toy", "--log", f"{attempt}/toy.log"]
    assert record["lsf_out"] == str(tmp_path / "broker" / "jobs" / "4242" / "lsf.out")
    csub = record["csub"]
    assert csub["commit"] == COMMIT and csub["session"] == "palette-toy"
    assert csub["env_identity_sha256"] == settings.csub.env_identity_sha256
    assert csub["mounts"][0] == {"path": str(tmp_path / "flow"), "mode": "rw"}
    assert csub["resolved"]["queue"] == "gpu_l4" and csub["resolved"]["slots"] == 4
    assert csub["resolved"]["sandbox"] == "bwrap"
    assert csub["client_config_sha256"] == hashlib.sha256(b'ssh_host = "login1"\n').hexdigest()
    assert "bsub" not in record


def test_the_end_of_a_long_job_name_is_what_csub_gets(tmp_path, settings):
    # The broker cuts a name to 64 characters from the left: the recording and step would go.
    name = "palette_flow_training_store_nov_20261220_v1_2026_11_05_17_58_18_Cam2010094_crops"
    sent = csub_backend.csub_job_name(name)
    assert sent == name[-64:] and sent.endswith("_2026_11_05_17_58_18_Cam2010094_crops")
    assert len(name) > 64 and len(sent) == 64
    assert csub_backend.csub_job_name("palette_flow_toy") == "palette_flow_toy"
    argv = csub_backend.submit_argv(attempt_dir=tmp_path / "flow" / "a", job_name=name,
                                    script=tmp_path / "flow" / "a" / "job.sh", settings=settings)
    assert argv[argv.index("--name") + 1] == sent


def test_the_client_runs_from_the_pinned_checkout_with_our_mounts_and_session(
    tmp_path, settings, monkeypatch
):
    monkeypatch.setenv("CSUB_MOUNTS", "/somewhere/else:rw")
    monkeypatch.setenv("CSUB_TRANSPORT", "unix")
    monkeypatch.setenv("PYTHONPATH", "/palette/src")
    env = csub_backend.client_environment(settings.csub)
    assert env["PYTHONPATH"] == str(tmp_path / "csub" / "src")
    assert env["CSUB_SESSION"] == "palette-toy" and "CSUB_TRANSPORT" not in env
    assert env["CSUB_MOUNTS"] == ",".join([
        f"{tmp_path / 'flow'}:rw", f"{tmp_path / 'stores'}:rw",
        f"{tmp_path / 'lsf-repo'}:ro", f"{tmp_path / 'env'}:ro"])


def _refusal_cases(tmp_path):
    return {
        "another commit": lambda world: world.update(commit="f" * 40),
        "uncommitted changes": lambda world: world.update(dirty=" M src/csub/cli.py\n"),
        "environment identity": lambda world: (tmp_path / "env" / "IDENTITY.json").write_text("{}"),
        "broker_jobs_dir is not a directory": lambda world: (tmp_path / "broker" / "jobs").rmdir(),
        "python is not an executable file": lambda world: (tmp_path / "env" / "bin" / "python").chmod(0o644),
    }


@pytest.mark.parametrize("case", [
    "another commit", "uncommitted changes", "environment identity",
    "broker_jobs_dir is not a directory", "python is not an executable file",
])
def test_submit_refuses_before_anything_is_created(tmp_path, settings, world, case):
    _refusal_cases(tmp_path)[case](world)
    attempt = tmp_path / "flow" / "step" / "attempt-1"
    runner, calls = _client([_completed(stdout=_answer())])
    message = {"another commit": "not the pinned", "uncommitted changes": "uncommitted changes",
               "environment identity": "not the configured"}.get(case, case)
    with pytest.raises(RuntimeError, match=message):
        submit(attempt_dir=attempt, job_name="j", remote_repo=tmp_path / "lsf-repo", argv=["x"],
               settings=settings, bsub_runner=runner)
    assert calls == [] and not attempt.exists()


def test_submit_refuses_paths_the_sandbox_would_not_see(tmp_path, settings):
    runner, calls = _client([_completed(stdout=_answer())])

    def attempt_submit(attempt, repo):
        submit(attempt_dir=attempt, job_name="j", remote_repo=repo, argv=["x"],
               settings=settings, bsub_runner=runner)

    with pytest.raises(RuntimeError, match="the attempt folder is not on a csub mount"):
        attempt_submit(tmp_path / "elsewhere" / "attempt-1", tmp_path / "lsf-repo")
    with pytest.raises(RuntimeError, match="the attempt folder must be on a read-write"):
        attempt_submit(tmp_path / "env" / "attempt-1", tmp_path / "lsf-repo")
    with pytest.raises(RuntimeError, match="the deployment must be on a read-only"):
        attempt_submit(tmp_path / "flow" / "attempt-1", tmp_path / "stores" / "repo")
    # A deployment that is a git worktree keeps its history in the main checkout.
    (tmp_path / "lsf-repo" / ".git").write_text("gitdir: /main/palette/.git/worktrees/ops-abc\n")
    with pytest.raises(RuntimeError, match="the deployment's git directory is not on a csub mount: "
                                           "/main/palette/.git"):
        attempt_submit(tmp_path / "flow" / "attempt-1", tmp_path / "lsf-repo")
    assert calls == []


def test_a_container_step_is_refused(tmp_path, settings):
    container = ContainerSpec(sif_path=tmp_path / "palette.sif", sif_sha256="0" * 64)
    with pytest.raises(ValueError, match="no Apptainer"):
        submit(attempt_dir=tmp_path / "flow" / "attempt-1", job_name="j",
               remote_repo=tmp_path / "lsf-repo", argv=["x"], settings=settings,
               bsub_runner=lambda *a, **k: pytest.fail("nothing is submitted"), container=container)


# --- the job script ----------------------------------------------------------------


def _run_job(tmp_path, settings, *, scratch: bool = True, py_exit: int = 0,
             attempt_name: str = "attempt-1"):
    repo = tmp_path / "lsf-repo"
    (repo / "scripts" / "py").write_text(
        "#!/usr/bin/env bash\n"
        'echo "{\\"python\\": \\"$PALETTE_PYTHON\\", \\"yolo\\": \\"$YOLO_CONFIG_DIR\\", '
        '\\"mpl\\": \\"$MPLCONFIGDIR\\", \\"path0\\": \\"${PATH%%:*}\\", \\"args\\": \\"$*\\"}"\n'
        f"exit {py_exit}\n")
    (repo / "scripts" / "py").chmod(0o755)
    attempt = tmp_path / "flow" / attempt_name
    attempt.mkdir(parents=True)
    (attempt / "job.sh").write_text(csub_backend.job_script(
        remote_repo=repo, attempt_dir=attempt, argv=["-m", "x", "y z"], csub=settings.csub))
    env = {"PATH": os.environ["PATH"]}
    if scratch:
        (tmp_path / "node-scratch").mkdir()
        env["TMPDIR"] = str(tmp_path / "node-scratch")
    completed = subprocess.run(["bash", str(attempt / "job.sh")], capture_output=True, text=True,
                               timeout=30, env=env)
    return attempt, completed


def test_the_job_uses_the_configured_interpreter_and_node_scratch(tmp_path, settings):
    attempt, completed = _run_job(tmp_path, settings, py_exit=75)
    assert completed.returncode == 75 and (attempt / "exit_code").read_text().strip() == "75"
    result = json.loads((attempt / "result.json").read_text())
    scratch = tmp_path / "node-scratch"
    assert result == {
        "python": str(tmp_path / "env" / "bin" / "python"),
        "yolo": str(scratch / "yolo"), "mpl": str(scratch / "mpl"),
        "path0": str(tmp_path / "env" / "bin"), "args": "-m x y z",
    }
    assert (scratch / "yolo").is_dir() and (attempt / "heartbeat").exists()


def test_the_job_runs_nothing_without_node_scratch_or_with_a_changed_environment(tmp_path, settings):
    attempt, completed = _run_job(tmp_path, settings, scratch=False)
    assert completed.returncode == 70 and (attempt / "exit_code").read_text().strip() == "70"
    assert "no node scratch" in (attempt / "payload.err").read_text()
    assert not (attempt / "result.json").exists()

    # A second attempt folder, not the first one emptied: the first job's heartbeat loop can
    # still write its file a moment after that job has exited.
    (tmp_path / "env" / "IDENTITY.json").write_text("{}")
    attempt, completed = _run_job(tmp_path, settings, attempt_name="attempt-2")
    assert completed.returncode == csub_backend.EXIT_ENV_MISMATCH == 78
    assert "does not match the configured" in (attempt / "payload.err").read_text()
    assert not (attempt / "result.json").exists()


# --- a submission the broker refused, and one nobody knows the outcome of -------------


def _attempt(tmp_path, settings, runner, cache, clock, sleep=None):
    return run_attempt(tmp_path / "flow" / "step", job_name="palette_flow_toy",
                       remote_repo=tmp_path / "lsf-repo", argv=["-m", "toy"], settings=settings,
                       cache=cache, bsub_runner=runner, clock=clock, sleep=sleep or clock.sleep)


def _finish(attempt: Path, clock: Clock, code: int = 0):
    def sleep(seconds):
        clock.sleep(seconds)
        (attempt / "result.json").write_text("{}")
        (attempt / "exit_code").write_text(f"{code}\n")

    return sleep


def test_a_job_the_broker_refused_was_not_submitted_and_the_next_attempt_may_start(tmp_path, settings):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    runner, calls = _client([
        _completed(returncode=3, stderr="csub: policy_violation: mount not allowed"),
        _completed(stdout=_answer("4243")),
    ])
    cache, served = _status(tmp_path, clock, settings, [_listing()])
    with pytest.raises(RuntimeError, match="csub refused the job \\(policy violation\\)"):
        _attempt(tmp_path, settings, runner, cache, clock)
    assert not (step / "attempt-1" / SUBMISSION_UNKNOWN_FILE).exists()
    assert unfinished_reason(step / "attempt-1") == "attempt was never submitted"

    result = _attempt(tmp_path, settings, runner, cache, clock, _finish(step / "attempt-2", clock))
    assert result.exit_code == 0 and result.job_id == "4243" and len(calls) == 2
    assert len(served) == 1  # one look while the new job had no evidence yet


def test_a_full_session_does_not_use_up_an_attempt(tmp_path, settings):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    runner, calls = _client([
        _completed(returncode=3, stderr="csub: policy_violation: session already has 100 "
                                        "pending jobs (limit 100); wait for some to start"),
        _completed(stdout=_answer("4243")),
    ])
    cache, _ = _status(tmp_path, clock, settings, [_listing()])
    with pytest.raises(RuntimeError, match="no room for another pending job"):
        _attempt(tmp_path, settings, runner, cache, clock)
    assert not (step / "attempt-1").exists()
    result = _attempt(tmp_path, settings, runner, cache, clock, _finish(step / "attempt-1", clock))
    assert result.exit_code == 0 and result.attempt_dir == step / "attempt-1"


@pytest.mark.parametrize("response, why", [
    (_completed(returncode=4, stderr="csub: transport_error: ssh died"), "csub exit 4 with no job id"),
    (_completed(returncode=5, stderr="csub: lsf_error: bsub timed out"), "csub exit 5 with no job id"),
    (_completed(returncode=8, stderr="csub: internal_error: finalize"), "csub exit 8 with no job id"),
    (_completed(returncode=0, stdout="not json"), "csub exit 0 with no job id"),
    (subprocess.TimeoutExpired(["csub"], 300), "no answer within 300s"),
])
def test_an_unknown_outcome_is_recorded_and_nothing_is_resubmitted_until_settled(
    tmp_path, settings, response, why
):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    runner, calls = _client([response])
    # The status call fails too: nothing can be settled.
    cache, served = _status(tmp_path, clock, settings, [_completed(returncode=4, stderr="ssh died")])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    unknown = json.loads((step / "attempt-1" / SUBMISSION_UNKNOWN_FILE).read_text())
    assert unknown["why"] == why and unknown["session"] == "palette-toy"
    assert unknown["job_name"] == "palette_flow_toy" and unknown["argv"] == ["-m", "toy"]
    assert unknown["returned_at"] == unknown["attempted_at"] == 1_000_000.0
    assert submission_unresolved(step / "attempt-1") and not attachable(step / "attempt-1")
    assert "outcome is unknown" in unfinished_reason(step / "attempt-1")

    for _ in range(3):
        clock.sleep(600)
        with pytest.raises(RuntimeError, match="still unknown"):
            _attempt(tmp_path, settings, runner, cache, clock)
    assert len(calls) == 1 and not (step / "attempt-2").exists()
    assert len(served) == 3


def test_a_listing_taken_too_soon_does_not_settle_an_unknown_submission(tmp_path, settings):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    runner, calls = _client([_completed(returncode=4)])
    cache, _ = _status(tmp_path, clock, settings, [_listing()])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    # The broker may still be running bjobs and then bsub, 120 s each, after our call died.
    for _ in range(4):
        clock.sleep(60)
        with pytest.raises(RuntimeError, match="still unknown"):
            _attempt(tmp_path, settings, runner, cache, clock)
    assert len(calls) == 1 and submission_unresolved(step / "attempt-1")


def test_a_listing_cached_just_before_the_settle_time_delays_settling_to_the_next_one(
    tmp_path, settings
):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    runner, calls = _client([_completed(returncode=4), _completed(stdout=_answer("4243"))])
    cache, served = _status(tmp_path, clock, settings, [_listing()])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    clock.sleep(299)
    with pytest.raises(RuntimeError, match="still unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)  # fetches a listing at 299 s
    clock.sleep(299)  # 598 s: the cache still serves the 299 s listing
    with pytest.raises(RuntimeError, match="still unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    assert len(served) == 1 and len(calls) == 1
    clock.sleep(1)  # 599 s: the cache refreshes, 5 minutes after its last call
    result = _attempt(tmp_path, settings, runner, cache, clock, _finish(step / "attempt-2", clock))
    assert result.attempt_dir == step / "attempt-2" and len(calls) == 2


def test_settling_counts_from_when_the_client_call_returned(tmp_path, settings):
    clock = Clock()
    step = tmp_path / "flow" / "step"

    def slow(argv, cwd=None):
        clock.sleep(300)  # the call hung for five minutes before it failed
        return _completed(returncode=4, stderr="ssh died")

    cache, _ = _status(tmp_path, clock, settings, [_listing()])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, slow, cache, clock)
    unknown = json.loads((step / "attempt-1" / SUBMISSION_UNKNOWN_FILE).read_text())
    assert unknown["returned_at"] - unknown["attempted_at"] == 300
    clock.sleep(200)  # 500 s after the attempt, but only 200 s after the call returned
    with pytest.raises(RuntimeError, match="still unknown"):
        _attempt(tmp_path, settings, slow, cache, clock)
    assert submission_unresolved(step / "attempt-1")


def test_an_unknown_submission_that_did_reach_lsf_is_adopted_not_resubmitted(tmp_path, settings):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    attempt = step / "attempt-1"
    runner, calls = _client([_completed(returncode=4, stderr="ssh died")])
    cache, _ = _status(tmp_path, clock, settings, [
        _listing(("4100", "DONE", "/another/cwd", "other"),
                 ("4242", "RUN", str(attempt), "palette_flow_toy"))])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    clock.sleep(600)

    result = _attempt(tmp_path, settings, runner, cache, clock, _finish(attempt, clock))
    assert result.exit_code == 0 and result.job_id == "4242" and result.attempt_dir == attempt
    assert len(calls) == 1  # one submission in all
    record = json.loads((attempt / "submission.json").read_text())
    assert record["csub"]["adopted"] is True and record["argv"] == ["-m", "toy"]
    assert record["adopted_from"] == {"listing_fetched_at": clock() - 60}
    assert record["lsf_out"] == str(tmp_path / "broker" / "jobs" / "4242" / "lsf.out")
    assert not submission_unresolved(attempt)


def test_the_broker_records_the_resolved_folder_and_that_still_matches(tmp_path, settings):
    clock = Clock()
    real = tmp_path / "flow" / "real-step"
    real.mkdir()
    (tmp_path / "flow" / "step").symlink_to(real)
    attempt = tmp_path / "flow" / "step" / "attempt-1"
    runner, calls = _client([_completed(returncode=4)])
    cache, _ = _status(tmp_path, clock, settings, [
        _listing(("4242", "RUN", str(real / "attempt-1"), "csub-palette_flow_toy"))])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    clock.sleep(600)
    result = _attempt(tmp_path, settings, runner, cache, clock, _finish(attempt, clock))
    assert result.job_id == "4242" and len(calls) == 1


def test_a_job_that_started_is_adopted_from_its_own_folder_when_nobody_remembers_it(
    tmp_path, settings
):
    # bsub accepted the job, but the broker reported an error and kept no record. The
    # status call is failing too, so nothing but the job's own folder names it.
    clock = Clock()
    step = tmp_path / "flow" / "step"
    attempt = step / "attempt-1"
    runner, calls = _client([_completed(returncode=5, stderr="csub: lsf_error: bsub timed out")])
    cache, served = _status(tmp_path, clock, settings, [_completed(returncode=4)])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    (attempt / ".csub" / "jobs" / "4242").mkdir(parents=True)  # csub's wrapper, when the job starts
    (attempt / ".csub" / "home").mkdir()
    (attempt / "heartbeat").touch()
    clock.sleep(30)

    result = _attempt(tmp_path, settings, runner, cache, clock, _finish(attempt, clock))
    assert result.exit_code == 0 and result.job_id == "4242" and result.attempt_dir == attempt
    assert len(calls) == 1 and served == []  # no second job, and no listing was needed
    record = json.loads((attempt / "submission.json").read_text())
    assert record["adopted_from"] == {"job_folder": str(attempt / ".csub" / "jobs" / "4242")}
    assert not (attempt / SUBMISSION_ABSENT_FILE).exists()


@pytest.mark.parametrize("leave, message", [
    (lambda attempt: (attempt / "heartbeat").touch(), "from a job but no csub job folder"),
    (lambda attempt: [(attempt / ".csub" / "jobs" / job).mkdir(parents=True) for job in ("7", "8")],
     "all ran in"),
])
def test_a_trace_of_a_job_that_cannot_be_named_is_never_settled_as_absent(
    tmp_path, settings, leave, message
):
    clock = Clock()
    attempt = tmp_path / "flow" / "step" / "attempt-1"
    runner, calls = _client([_completed(returncode=4)])
    cache, _ = _status(tmp_path, clock, settings, [_listing()])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    leave(attempt)
    clock.sleep(7200)
    with pytest.raises(RuntimeError, match=message):
        _attempt(tmp_path, settings, runner, cache, clock)
    assert len(calls) == 1 and submission_unresolved(attempt)


def test_an_unknown_submission_that_never_reached_lsf_lets_a_new_attempt_start(tmp_path, settings):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    runner, calls = _client([_completed(returncode=4), _completed(stdout=_answer("4243"))])
    cache, _ = _status(tmp_path, clock, settings, [
        _listing(("4100", "DONE", "/another/cwd", "palette_flow_toy"))])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    clock.sleep(600)

    result = _attempt(tmp_path, settings, runner, cache, clock, _finish(step / "attempt-2", clock))
    assert result.exit_code == 0 and result.attempt_dir == step / "attempt-2" and len(calls) == 2
    absent = json.loads((step / "attempt-1" / SUBMISSION_ABSENT_FILE).read_text())
    assert absent["schema"] == csub_backend.ABSENT_SCHEMA and absent["jobs_listed"] == 1
    assert not submission_unresolved(step / "attempt-1")


@pytest.mark.parametrize("entries, message", [
    # LSF has a job of this session that the broker has no record of. Its name is
    # LSF's ("csub-" and the broker's cut of ours), so the name cannot clear it.
    ([("4242", "RUN", None, "csub-palette_flow_toy")], "with no broker record"),
    ([("4242", "PEND", None, "csub-something_else")], "with no broker record"),
    ([("4242", "PEND", None, None)], "with no broker record"),
    ([("4242", "RUN", "ATTEMPT", "a"), ("4243", "RUN", "ATTEMPT", "b")], "all run in"),
])
def test_a_listing_that_cannot_tell_refuses_to_settle(tmp_path, settings, entries, message):
    clock = Clock()
    step = tmp_path / "flow" / "step"
    entries = [(job, state, str(step / "attempt-1") if cwd == "ATTEMPT" else cwd, name)
               for job, state, cwd, name in entries]
    runner, calls = _client([_completed(returncode=4)])
    cache, _ = _status(tmp_path, clock, settings, [_listing(*entries)])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    clock.sleep(600)
    with pytest.raises(RuntimeError, match=message):
        _attempt(tmp_path, settings, runner, cache, clock)
    assert len(calls) == 1 and submission_unresolved(step / "attempt-1")


def test_other_settings_cannot_settle_a_csub_submission(tmp_path, settings):
    clock = Clock()
    runner, calls = _client([_completed(returncode=4)])
    cache, _ = _status(tmp_path, clock, settings, [_listing()])
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        _attempt(tmp_path, settings, runner, cache, clock)
    bsub = parse_lsf_settings({"submit_host": "login1-citrus-poller"})
    clock.sleep(600)
    with pytest.raises(RuntimeError, match="these settings cannot settle it"):
        _attempt(tmp_path, bsub, lambda *a, **k: pytest.fail("no bsub"), cache, clock)
    assert len(calls) == 1


# --- status and waiting ---------------------------------------------------------------


def test_status_is_one_shared_session_call_at_most_every_five_minutes(tmp_path, settings):
    clock = Clock()
    cache, served = _status(tmp_path, clock, settings, [
        _listing(("1", "PEND", "/a", "x"), ("2", "RUN", "/b", "y"), ("3", "SUSP", "/c", "z"),
                 ("4", "DONE", "/d", "w"), ("5", "EXIT", "/e", "v"), ("6", "UNKNOWN", "/f", "u")),
        _completed(returncode=4, stderr="csub: transport_error"),
    ])
    other, _ = _status(tmp_path, clock, settings, [_listing()])  # a second waiting step
    first = cache.get()
    assert other.get() == first and len(served) == 1
    assert first["jobs"] == {"1": "PEND", "2": "RUN", "3": "SUSP", "4": "DONE", "5": "EXIT"}
    assert first["jobs_complete"] is True and first["cwds"]["6"] == "/f"
    assert cache.path.name == "csub_palette-toy_cache.json"
    clock.sleep(299)
    cache.get()
    assert other.get() == first and len(served) == 1
    clock.sleep(1)
    failed = cache.get()
    assert len(served) == 2 and failed["ok"] is False and "transport_error" in failed["error"]
    # A failed call keeps the last good listing and when it was taken.
    assert failed["jobs"] == first["jobs"] and failed["cwds"] == first["cwds"]
    assert failed["jobs_fetched_at"] == first["jobs_fetched_at"]


@pytest.mark.parametrize("completed", [
    _completed(stdout="not json"),
    _completed(stdout='{"jobs": []}'),
    _completed(stdout='[{"state": "RUN"}]'),
])
def test_an_unreadable_status_answer_is_a_failed_call(completed):
    listing = csub_backend.interpret_status(completed)
    assert listing.ok is False and listing.complete is False and listing.jobs == {}


def _submitted(tmp_path, settings, clock, job_id="4242") -> Path:
    attempt = tmp_path / "flow" / "step" / "attempt-1"
    runner, _ = _client([_completed(stdout=_answer(job_id))])
    submit(attempt_dir=attempt, job_name="j", remote_repo=tmp_path / "lsf-repo", argv=["x"],
           settings=settings, bsub_runner=runner, clock=clock)
    return attempt


def test_the_lsf_footer_is_read_from_the_brokers_job_folder(tmp_path, settings):
    clock = Clock()
    attempt = _submitted(tmp_path, settings, clock)
    cache, served = _status(tmp_path, clock, settings, [_listing()])
    assert attachable(attempt)
    # A footer in the attempt folder is not this job's: csub's LSF output is elsewhere.
    (attempt / "lsf.out").write_text(FOOTER)
    assert attachable(attempt)
    broker = tmp_path / "broker" / "jobs" / "4242"
    broker.mkdir()
    (broker / "lsf.out").write_text(FOOTER)
    assert not attachable(attempt)
    result = wait(attempt, settings=settings, cache=cache, clock=clock, sleep=clock.sleep)
    assert result.exit_code == 1 and "without an exit record" in result.reason
    assert served == [] and unfinished_reason(attempt) == "LSF job ended without an exit record"


def test_a_job_csub_no_longer_lists_is_lost_after_two_listings_five_minutes_apart(tmp_path, settings):
    clock = Clock()
    attempt = _submitted(tmp_path, settings, clock)
    cache, served = _status(tmp_path, clock, settings, [
        _listing(("4242", "PEND", str(attempt), "j")),
        # LSF forgot the job and it recorded no exit code: csub says UNKNOWN.
        _listing(("4242", "UNKNOWN", str(attempt), "j")),
    ])
    started = clock()
    result = wait(attempt, settings=settings, cache=cache, clock=clock, sleep=clock.sleep)
    assert "no longer knows the job" in result.reason and read_lost(attempt)["lsf_state"] is None
    # Listed at 0 s; unlisted at 300 s (too soon after submission to count) and at
    # 600 s (first look); recorded on the second look at 900 s. Four calls in 15 minutes.
    assert len(served) == 4 and clock() - started == 900
    fetched = read_lost(attempt)["jobs_fetched_at"]
    assert fetched - started == 900


def test_an_ended_csub_job_with_no_exit_record_is_lost_after_the_grace_poll(tmp_path, settings):
    clock = Clock()
    attempt = _submitted(tmp_path, settings, clock)
    cache, _ = _status(tmp_path, clock, settings, [_listing(("4242", "EXIT", str(attempt), "j"))])
    result = wait(attempt, settings=settings, cache=cache, clock=clock, sleep=clock.sleep)
    assert "LSF reports EXIT" in result.reason and not attachable(attempt)


def test_scheduler_cache_picks_the_backend(tmp_path, settings):
    bsub = parse_lsf_settings({"submit_host": "login1-citrus-poller"})
    state = tmp_path / "flow" / "lsf"
    cache = scheduler_cache(state, bsub)
    assert cache.path == state / "bjobs_cache.json" and cache.min_interval_s == 300
    assert cache.carry == ()
    csub = scheduler_cache(state, settings)
    assert csub.path == state / "csub_palette-toy_cache.json" and csub.min_interval_s == 300


# --- bsub is unchanged -------------------------------------------------------------------


def test_a_bsub_submission_and_its_cache_are_as_before(tmp_path):
    settings = parse_lsf_settings({"submit_host": "login1-citrus-poller", "queue": "short"})
    clock = Clock()
    attempt = tmp_path / "attempt-1"
    commands = []

    def bsub(command, cwd=None):
        commands.append(command)
        return _completed(stdout="Job <4242> is submitted to queue <short>.\n")

    submit(attempt_dir=attempt, job_name="j", remote_repo=Path("/repo"), argv=["x"],
           settings=settings, bsub_runner=bsub, clock=clock)
    record = json.loads((attempt / "submission.json").read_text())
    assert sorted(record) == ["argv", "bsub", "job_id", "job_name", "remote_repo", "schema",
                              "submitted_at"]
    assert commands[0] == ["bsub", "-J", "j", "-n", "1", "-W", "4:00", "-R", "rusage[mem=16G]",
                           "-oo", str(attempt / "lsf.out"), "-eo", str(attempt / "lsf.err"),
                           "-q", "short", "bash", str(attempt / "job.sh")]
    (attempt / "lsf.out").write_text(FOOTER)
    assert not attachable(attempt)

    cache = BjobsCache(tmp_path / "lsf", min_interval_s=300,
                       query=lambda: _completed(stdout="4242 RUN\n"), clock=clock)
    assert sorted(cache.get()) == ["error", "fetched_at", "jobs", "jobs_complete",
                                   "jobs_fetched_at", "ok"]
    assert sorted(path.name for path in (tmp_path / "lsf").iterdir()) == ["bjobs.lock",
                                                                         "bjobs_cache.json"]


# --- a chain on csub ------------------------------------------------------------------------


CHAIN_DEFINITION = {
    "schema": flow_chain.DEFINITION_SCHEMA,
    "chain_id": "toy",
    "task_keys": ["made_path"],
    "steps": [{
        "name": "make", "needs": [], "where": "lsf", "destination": "made_path",
        "argv": ["-m", "toy.make", "--out", "{task.made_path}"],
        "validator": {"name": "toy_file", "task_keys": ["made_path"]},
    }],
}
REC = "2026_11_05_17_58_18_Cam2010094"


def _chain(tmp_path, monkeypatch, made_path: Path):
    def toy_file(values):
        path = Path(values["made_path"])
        if not path.is_file():
            raise probes.ProbeNotSatisfied(f"{path} is missing")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setitem(probes.VALIDATORS, "toy_file", toy_file)
    config = flow_chain.parse_config({
        "schema": flow_chain.CONFIG_SCHEMA,
        "chain_id": "toy",
        "campaign_id": "csub_v1",
        "flow_root": str(tmp_path / "flow"),
        "tasks_dir": str(tmp_path / "tasks"),
        "ops_deployment": str(tmp_path / "ops"),
        "lsf_repo": str(tmp_path / "lsf-repo"),
        "lsf": _lsf_raw(tmp_path),
        "steps": {"make": {"lsf": {"queue": "short", "ncores": 2, "walltime": "0:30"}}},
    }, load_definition=lambda _ops, _chain: CHAIN_DEFINITION)
    task = flow_chain.seal_task("toy", REC, {"made_path": str(made_path)})
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / f"{REC}.json").write_text(json.dumps(task))

    def git(argv):
        if argv[3:] == ["rev-parse", "HEAD"]:
            return _completed(stdout="c" * 40 + "\n")
        return _completed(stdout="")

    return config, git


def test_a_chain_step_runs_through_csub_and_is_validated_as_usual(tmp_path, world, monkeypatch, capsys):
    made = tmp_path / "stores" / REC / "made.txt"
    made.parent.mkdir(parents=True)
    config, git = _chain(tmp_path, monkeypatch, made)
    clock = Clock()
    runner, calls = _client([_completed(stdout=_answer())])
    settings = config.steps["make"].lsf
    cache, served = _status(tmp_path, clock, settings, [_listing()])

    def finish(seconds):
        clock.sleep(seconds)
        made.write_text("made")
        (config.step_dir(REC, "make") / "attempt-1" / "exit_code").write_text("0\n")

    code = flow_chain.run_step(config, REC, "make", runner=git, cache=cache, bsub_runner=runner,
                               clock=clock, sleep=finish)
    assert code == 0, capsys.readouterr().err
    assert calls[0][0][:2] == ["submit", "--name"] and "--queue" in calls[0][0]
    sentinel = json.loads(config.sentinel_path(REC, "make").read_text())
    assert sentinel["lsf_job_id"] == "4242" and sentinel["attempt_dir"].endswith("make/attempt-1")
    assert len(served) == 1  # one look while the new job had no evidence yet


def test_a_chain_step_whose_destination_the_sandbox_cannot_write_is_refused(
    tmp_path, world, monkeypatch, capsys
):
    config, git = _chain(tmp_path, monkeypatch, tmp_path / "elsewhere" / REC / "made.txt")
    clock = Clock()
    runner, calls = _client([_completed(stdout=_answer())])
    cache, _ = _status(tmp_path, clock, config.steps["make"].lsf, [_listing()])
    code = flow_chain.run_step(config, REC, "make", runner=git, cache=cache, bsub_runner=runner,
                               clock=clock, sleep=clock.sleep)
    assert code == 65 and calls == []
    assert "the step's destination folder is not on a csub mount" in capsys.readouterr().err


def test_a_chain_settles_an_unknown_submission_before_it_counts_attempts(
    tmp_path, world, monkeypatch, capsys
):
    made = tmp_path / "stores" / REC / "made.txt"
    made.parent.mkdir(parents=True)
    config, git = _chain(tmp_path, monkeypatch, made)
    clock = Clock()
    attempt = config.step_dir(REC, "make") / "attempt-1"
    runner, calls = _client([_completed(returncode=4, stderr="ssh died")])
    cache, _ = _status(tmp_path, clock, config.steps["make"].lsf, [
        _completed(returncode=4), _listing(("4242", "RUN", str(attempt), "x"))])

    def run(sleep):
        return flow_chain.run_step(config, REC, "make", runner=git, cache=cache,
                                   bsub_runner=runner, clock=clock, sleep=sleep)

    assert run(clock.sleep) == 1 and "outcome is unknown" in capsys.readouterr().err
    clock.sleep(10)
    assert run(clock.sleep) == 1 and "still unknown" in capsys.readouterr().err
    row = flow_chain.status_rows(config)[0]
    assert row["state"] == "failed" and "outcome is unknown" in row["detail"]
    clock.sleep(600)

    def finish(seconds):
        clock.sleep(seconds)
        made.write_text("made")
        (attempt / "exit_code").write_text("0\n")

    assert run(finish) == 0 and len(calls) == 1
    assert json.loads(config.sentinel_path(REC, "make").read_text())["lsf_job_id"] == "4242"
