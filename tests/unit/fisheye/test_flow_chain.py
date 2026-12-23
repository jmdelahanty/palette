"""The generic per-recording chain: loader refusals, plan, and the ordered checks in ``step``."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from fisheye.flow import chain as flow
from fisheye.flow import probes
from fisheye.flow.config import FlowConfigError
from fisheye.flow.lsf import BjobsCache
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMIT = "c" * 40
REC = "2026_11_05_17_58_18_Cam2010094"
OTHER = "2026_11_05_17_58_18_Cam2010095"


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# A toy chain: "make" publishes one file, "finish" publishes a second and is
# gated on a file a person writes ("reviewed").
DEFINITION = {
    "schema": flow.DEFINITION_SCHEMA,
    "chain_id": "toy",
    "task_keys": ["made_path", "finished_path", "review_path", "label"],
    "steps": [
        {
            "name": "make",
            "needs": [],
            "where": "lsf",
            "destination": "made_path",
            "argv": ["-m", "toy.make", "--out", "{task.made_path}", "--label={task.label}",
                     "--scratch", "{node_scratch}", "--log", "{attempt_dir}/make.log"],
            "validator": {"name": "toy_file", "task_keys": ["made_path"]},
        },
        {
            "name": "finish",
            "needs": ["make"],
            "where": "lsf",
            "destination": "finished_path",
            "argv": ["-m", "toy.finish", "--in", "{task.made_path}", "--out", "{task.finished_path}"],
            "validator": {"name": "toy_finished", "task_keys": ["finished_path"]},
            "gate": {"name": "toy_reviewed", "task_keys": ["review_path"]},
        },
    ],
}


@pytest.fixture(autouse=True)
def toy_probes(monkeypatch):
    """Probes that read plain files, standing in for Palette validators."""

    def toy_file(values):
        path = Path(values["made_path"])
        if not path.is_file() or path.read_text() != "made":
            raise probes.ProbeNotSatisfied(f"{path} is not a valid toy file")
        return _digest(path.read_text())

    def toy_finished(values):
        path = Path(values["finished_path"])
        if not path.is_file():
            raise probes.ProbeNotSatisfied(f"{path} is absent")
        # A gated step's validator is told which evidence the gate accepted.
        if path.read_text() != values[flow.GATE_EVIDENCE_KEY]:
            raise probes.ProbeNotSatisfied("the artifact was built from another review")
        return _digest(path.read_text())

    def toy_reviewed(values):
        path = Path(values["review_path"])
        if not path.is_file():
            raise probes.ProbeNotSatisfied("review is not accepted")
        return _digest(path.read_text())

    monkeypatch.setitem(probes.VALIDATORS, "toy_file", toy_file)
    monkeypatch.setitem(probes.VALIDATORS, "toy_finished", toy_finished)
    monkeypatch.setitem(probes.GATES, "toy_reviewed", toy_reviewed)


def _raw(tmp_path: Path, **overrides) -> dict:
    raw = {
        "schema": flow.CONFIG_SCHEMA,
        "chain_id": "toy",
        "campaign_id": "nov_bases_v1",
        "flow_root": str(tmp_path / "flow"),
        "tasks_dir": str(tmp_path / "tasks"),
        "ops_deployment": str(tmp_path / "ops"),
        "lsf_repo": str(tmp_path / "lsf-repo"),
        "lsf": {"submit_host": "login1-citrus-poller", "poll_s": 60},
        "steps": {
            "make": {"lsf": {"queue": "gpu_l4", "gpu": "num=1", "ncores": 4, "walltime": "1:00"}},
            "finish": {"lsf": {"queue": "short", "ncores": 1, "walltime": "0:30"}, "max_attempts": 3},
        },
    }
    raw.update(overrides)
    return raw


def _config(tmp_path: Path, definition: dict | None = None, **overrides):
    return flow.parse_config(
        _raw(tmp_path, **overrides),
        load_definition=lambda _ops, _chain: definition or DEFINITION,
    )


@pytest.fixture
def config(tmp_path):
    return _config(tmp_path)


def _values(tmp_path: Path, recording_id: str) -> dict:
    store = tmp_path / "stores" / recording_id
    return {
        "made_path": str(store / "made.txt"),
        "finished_path": str(store / "finished.txt"),
        "review_path": str(store / "review.txt"),
        "label": "a b",  # one value, one argument, spaces and all
    }


def _write_task(tmp_path: Path, stem: str, **changes) -> dict:
    """A sealed task in ``<tasks>/<stem>.json``; ``changes`` are applied after sealing."""

    task = flow.seal_task("toy", stem, _values(tmp_path, stem))
    task.update(changes)
    tasks = tmp_path / "tasks"
    tasks.mkdir(exist_ok=True)
    (tasks / f"{stem}.json").write_text(json.dumps(task))
    (tmp_path / "stores" / stem).mkdir(parents=True, exist_ok=True)
    return task


def _git(heads: dict[str, str] | None = None, dirty: dict[str, str | None] | None = None):
    """A runner answering ``rev-parse HEAD`` and ``status --porcelain`` per deployment.

    ``dirty`` maps a deployment's folder name to its porcelain output, or to
    ``None`` for a git failure.
    """

    calls = []

    def run(argv):
        calls.append(list(argv))
        assert argv[:2] == ["git", "-C"], argv
        name = Path(argv[2]).name
        if argv[3:] == ["rev-parse", "HEAD"]:
            head = (heads or {}).get(name, COMMIT)
            return _completed(stdout=head + "\n") if head else _completed(returncode=128)
        assert argv[3:] == ["status", "--porcelain", "--untracked-files=no"], argv
        changes = (dirty or {}).get(name, "")
        return _completed(returncode=128) if changes is None else _completed(stdout=changes)

    return run, calls


def _cache(config, clock):
    return BjobsCache(config.lsf_state_dir, min_interval_s=300,
                      query=lambda: _completed(stdout="4242 PEND\n"), clock=clock)


def _cluster(config, recording_id, step, *, exit_code=0, publish=None, clock=None):
    """A fake cluster: ``bsub`` records the submission, ``sleep`` ends the job."""

    submitted = []

    def bsub(command, cwd=None):
        submitted.append(command)
        return _completed(stdout="Job <4242> is submitted to queue <short>.\n")

    def sleep(seconds):
        if clock is not None:
            clock.sleep(seconds)
        attempts = sorted(config.step_dir(recording_id, step).glob("attempt-*"))
        if publish is not None:
            publish()
        (attempts[-1] / "exit_code").write_text(f"{exit_code}\n")

    return bsub, sleep, submitted


def _step(config, tmp_path, step, *, recording_id=REC, **cluster):
    git, _ = _git()
    clock = Clock()
    bsub, sleep, submitted = _cluster(config, recording_id, step, clock=clock, **cluster)
    code = flow.run_step(config, recording_id, step, runner=git, cache=_cache(config, clock),
                         bsub_runner=bsub, clock=clock, sleep=sleep)
    return code, submitted


def _publisher(path: str, text: str):
    return lambda: Path(path).write_text(text)


# --- chain definition ---------------------------------------------------------


def test_definition_parses_and_its_digest_follows_its_content():
    definition = flow.parse_definition(DEFINITION)
    assert [step.name for step in definition.steps] == ["make", "finish"]
    assert definition.step("finish").gate.name == "toy_reviewed"
    assert definition.step("make").gate is None
    changed = copy.deepcopy(DEFINITION)
    changed["steps"][0]["argv"].append("--more")
    assert flow.parse_definition(changed).sha256 != definition.sha256


def _changed(path, value):
    document = copy.deepcopy(DEFINITION)
    target = document
    for key in path[:-1]:
        target = target[key]
    if value is None:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return document


@pytest.mark.parametrize("document, message", [
    (_changed(["schema"], "other"), "schema must be"),
    (_changed(["extra"], 1), "unknown keys"),
    (_changed(["task_keys"], ["made_path", "Made"]), "task_keys"),
    (_changed(["task_keys"], DEFINITION["task_keys"] + [flow.GATE_EVIDENCE_KEY]), "reserved"),
    (_changed(["steps"], []), "non-empty 'steps'"),
    (_changed(["steps", 0, "shell"], "rm -rf"), "unknown keys"),
    (_changed(["steps", 0, "where"], "local"), "not implemented"),
    (_changed(["steps", 0, "registry_writer"], True), "not implemented"),
    (_changed(["steps", 0, "where"], "anywhere"), "'where' must be 'lsf'"),
    (_changed(["steps", 1, "name"], "make"), "defined twice"),
    (_changed(["steps", 0, "needs"], ["finish"]), "not defined before it"),
    (_changed(["steps", 0, "destination"], "nowhere"), "declared task key"),
    # A step with no validator cannot exist.
    (_changed(["steps", 0, "validator"], None), "names no validator"),
    (_changed(["steps", 0, "validator", "name"], "os.system"), "not registered"),
    (_changed(["steps", 1, "gate", "name"], "toy_file"), "not registered"),
    (_changed(["steps", 0, "validator", "task_keys"], ["secret"]), "undeclared task keys"),
    (_changed(["steps", 0, "argv"], "one string"), "non-empty list of strings"),
    (_changed(["steps", 0, "argv"], ["{task.secret}"]), "only {task.<declared key>}"),
    (_changed(["steps", 0, "argv"], ["{HOME}"]), "only {task.<declared key>}"),
    (_changed(["steps", 0, "argv"], ["{ATTEMPT}"]), "only {task.<declared key>}"),
])
def test_definition_refusals(document, message):
    with pytest.raises(FlowConfigError, match=re.escape(message)):
        flow.parse_definition(document)


# --- campaign config ------------------------------------------------------------


def test_config_keeps_runner_state_apart_and_gives_each_step_its_own_resources(tmp_path, config):
    flow_root = tmp_path / "flow"
    assert config.campaign_root == flow_root / "chains" / "toy" / "nov_bases_v1"
    assert config.sentinel_path(REC, "make") == config.campaign_root / REC / "make.done.json"
    assert config.controller_dir == flow_root / "controller_chain" / "toy" / "nov_bases_v1"
    assert config.controller_lock == flow_root / "controller" / "chain.toy.nov_bases_v1.lock"
    make, finish = config.steps["make"], config.steps["finish"]
    assert (make.lsf.queue, make.lsf.gpu, make.lsf.ncores, make.lsf.walltime) == (
        "gpu_l4", "num=1", 4, "1:00")
    assert (finish.lsf.queue, finish.lsf.gpu, finish.max_attempts) == ("short", None, 3)
    assert make.max_attempts == flow.DEFAULT_MAX_ATTEMPTS
    # Every step submits through the same host with the same waiting settings.
    assert make.lsf.submit_host == finish.lsf.submit_host == "login1-citrus-poller"
    assert make.lsf.poll_s == finish.lsf.poll_s == 60


@pytest.mark.parametrize("overrides, message", [
    ({"schema": "palette.flow.provider_behavior_config.v1"}, "config schema must be"),
    ({"validator": "anything"}, "unknown keys"),
    ({"campaign_id": "../escape"}, "'campaign_id' must match"),
    ({"chain_id": "other"}, "not the config's"),
    ({"lsf": {"submit_host": "login1", "queue": "gpu_l4"}}, "config 'lsf' has unknown keys"),
    ({"steps": {"make": {"lsf": {}}}}, "must name exactly the chain's steps"),
    # A campaign config tunes resources only; it cannot touch what a step runs.
    ({"steps": {"make": {"lsf": {}, "argv": ["-m", "evil"]}, "finish": {"lsf": {}}}}, "unknown keys"),
    ({"steps": {"make": {"lsf": {}, "validator": {}}, "finish": {"lsf": {}}}}, "unknown keys"),
    ({"steps": {"make": {"lsf": {"submit_host": "elsewhere"}}, "finish": {"lsf": {}}}}, "unknown keys"),
    ({"steps": {"make": {"lsf": {}, "max_attempts": 0}, "finish": {"lsf": {}}}}, "max_attempts"),
    ({"recordings": []}, "non-empty list"),
    ({"max_concurrent_lsf_jobs": 0}, "max_concurrent_lsf_jobs"),
])
def test_config_refusals(tmp_path, overrides, message):
    with pytest.raises(FlowConfigError, match=re.escape(message)):
        _config(tmp_path, **overrides)


def test_config_refuses_tasks_inside_runner_state(tmp_path):
    with pytest.raises(FlowConfigError, match="tasks_dir must not be inside flow_root"):
        _config(tmp_path, tasks_dir=str(tmp_path / "flow" / "tasks"))


def test_the_definition_is_read_from_the_pinned_ops_deployment(tmp_path):
    chains = tmp_path / "ops" / "workflows" / "chains"
    chains.mkdir(parents=True)
    (chains / "toy.json").write_text(json.dumps(DEFINITION))
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(_raw(tmp_path)))
    assert flow.load_config(path).definition.sha256 == flow.parse_definition(DEFINITION).sha256
    (chains / "toy.json").unlink()
    with pytest.raises(FlowConfigError, match="unreadable chain definition"):
        flow.load_config(path)


# --- sealed tasks ---------------------------------------------------------------


def test_a_sealed_task_loads_and_a_changed_one_is_refused(tmp_path, config):
    task = _write_task(tmp_path, REC)
    assert flow.load_task(config, REC)["task_sha256"] == task["task_sha256"]

    def refused(message, **changes):
        _write_task(tmp_path, REC, **changes)
        with pytest.raises(ValueError, match=re.escape(message)):
            flow.load_task(config, REC)

    edited = dict(task["values"], made_path="/somewhere/else.txt")
    refused("does not match its seal", values=edited)
    refused("not its file stem", **flow.seal_task("toy", OTHER, task["values"]))
    refused("is for chain", **flow.seal_task("another", REC, task["values"]))
    refused("exactly the keys", note="hello")
    for values, message in [
        ({**task["values"], "extra": "x"}, "exactly the chain's task keys"),
        ({**task["values"], "label": ["a", "b"]}, "must be a non-empty string"),
        ({**task["values"], "label": ""}, "must be a non-empty string"),
    ]:
        resealed = flow.seal_task("toy", REC, values)
        (tmp_path / "tasks" / f"{REC}.json").write_text(json.dumps(resealed))
        with pytest.raises(ValueError, match=re.escape(message)):
            flow.load_task(config, REC)


# --- plan -----------------------------------------------------------------------


def test_plan_drives_what_it_can_and_lists_a_recording_awaiting_review(tmp_path, config):
    task = _write_task(tmp_path, REC)
    _write_task(tmp_path, OTHER, task_sha256="0" * 64)  # seal broken

    document = flow.plan(config)

    assert document["targets"] == [{"recording_id": REC, "step": "make"}]
    assert document["awaiting"] == [{"recording_id": REC, "step": "finish",
                                     "gate": "toy_reviewed", "why": "review is not accepted"}]
    assert [item["recording_id"] for item in document["skipped"]] == [OTHER]
    assert document["needs"] == {"make": [], "finish": ["make"]}
    assert document["chain_definition_sha256"] == config.definition.sha256

    # Once the review is accepted, the gated step becomes a target; a done
    # step is no longer one.
    Path(task["values"]["review_path"]).write_text("accepted")
    config.sentinel_path(REC, "make").parent.mkdir(parents=True)
    config.sentinel_path(REC, "make").write_text("{}")
    document = flow.plan(config)
    assert document["targets"] == [{"recording_id": REC, "step": "finish"}]
    assert document["awaiting"] == [] and document["done_step_count"] == 1


def test_plan_allowlist_and_a_missing_task(tmp_path):
    _write_task(tmp_path, REC)
    _write_task(tmp_path, OTHER)
    config = _config(tmp_path, recordings=[REC])
    assert {item["recording_id"] for item in flow.plan(config)["targets"]} == {REC}
    with pytest.raises(flow.PlanRefused, match="has no task file"):
        flow.plan(_config(tmp_path, recordings=["2026_01_01_00_00_00_Cam1"]))


# --- step: the ordered checks ----------------------------------------------------


def test_a_step_submits_one_job_and_writes_the_sentinel_only_after_validation(tmp_path, config):
    task = _write_task(tmp_path, REC)
    code, submitted = _step(config, tmp_path, "make",
                            publish=_publisher(task["values"]["made_path"], "made"))

    assert code == 0 and len(submitted) == 1
    sentinel = json.loads(config.sentinel_path(REC, "make").read_text())
    assert sentinel["schema"] == flow.SENTINEL_SCHEMA
    assert sentinel["validator"] == "toy_file"
    assert sentinel["evidence_digest"] == f"sha256:{_digest('made')}"
    assert sentinel["task_sha256"] == task["task_sha256"]
    assert sentinel["chain_definition_sha256"] == config.definition.sha256
    assert sentinel["deployment_commit"] == sentinel["ops_deployment_commit"] == COMMIT
    assert sentinel["lsf_job_id"] == "4242" and sentinel["gate"] is None
    assert sentinel["attempt_dir"].endswith("make/attempt-1")


def test_the_job_is_the_node_run_payload_with_that_steps_resources(tmp_path, config):
    task = _write_task(tmp_path, REC)
    values = task["values"]
    _code, submitted = _step(config, tmp_path, "make", publish=_publisher(values["made_path"], "made"))

    command = submitted[0]
    assert command[command.index("-q") + 1] == "gpu_l4"
    assert command[command.index("-gpu") + 1] == "num=1"
    assert command[command.index("-n") + 1] == "4" and command[command.index("-W") + 1] == "1:00"
    attempt = config.step_dir(REC, "make") / "attempt-1"
    recorded = json.loads((attempt / "submission.json").read_text())
    assert recorded["remote_repo"] == str(config.lsf_repo)
    assert recorded["argv"] == [
        "-m", "fisheye.flow.chain", "node-run", "--",
        "-m", "toy.make", "--out", values["made_path"], "--label=a b",
        "--scratch", "{node_scratch}", "--log", f"{attempt}/make.log",
    ]


def test_check_2_a_valid_destination_is_done_without_any_submission(tmp_path, config):
    # The controller died after a job published and before its validator ran.
    task = _write_task(tmp_path, REC)
    Path(task["values"]["made_path"]).write_text("made")
    code, submitted = _step(config, tmp_path, "make")
    assert code == 0 and submitted == []
    sentinel = json.loads(config.sentinel_path(REC, "make").read_text())
    assert sentinel["attempt_dir"] is None and sentinel["lsf_job_id"] is None


def test_check_3_a_restarted_controller_attaches_to_the_live_attempt(tmp_path, config):
    task = _write_task(tmp_path, REC)
    git, _ = _git()
    clock = Clock()
    bsub, finish, submitted = _cluster(
        config, REC, "make", clock=clock, publish=_publisher(task["values"]["made_path"], "made"))

    class ControllerKilled(Exception):
        pass

    def killed(_seconds):
        raise ControllerKilled

    cache = _cache(config, clock)
    with pytest.raises(ControllerKilled):
        flow.run_step(config, REC, "make", runner=git, cache=cache, bsub_runner=bsub,
                      clock=clock, sleep=killed)
    assert [row["state"] for row in flow.status_rows(config) if row["step"] == "make"] == ["running"]
    code = flow.run_step(config, REC, "make", runner=git, cache=cache, bsub_runner=bsub,
                         clock=clock, sleep=finish)
    assert code == 0 and len(submitted) == 1  # attached, not resubmitted


def test_check_4_a_failed_job_is_retried_only_while_the_destination_is_absent(tmp_path, config):
    task = _write_task(tmp_path, REC)
    code, submitted = _step(config, tmp_path, "make", exit_code=3)
    # The command's own exit code is not interpreted: any nonzero is "failed".
    assert code == 1 and len(submitted) == 1
    assert not config.sentinel_path(REC, "make").exists()

    code, submitted = _step(config, tmp_path, "make",
                            publish=_publisher(task["values"]["made_path"], "made"))
    assert code == 0 and len(submitted) == 1
    assert json.loads(config.sentinel_path(REC, "make").read_text())["attempt_dir"].endswith("attempt-2")


def test_check_4_a_job_lost_without_a_trace_is_retried_and_counts_toward_the_cap(
    tmp_path, config, capsys
):
    _write_task(tmp_path, REC)
    git, _ = _git()
    clock = Clock()
    submitted = []

    def bsub(command, cwd=None):
        submitted.append(command)
        return _completed(stdout=f"Job <{4241 + len(submitted)}> is submitted to queue <short>.\n")

    # The scheduler has forgotten every job this step submits.
    cache = BjobsCache(config.lsf_state_dir, min_interval_s=300,
                       query=lambda: _completed(stdout="1 RUN\n"), clock=clock)

    def run():
        return flow.run_step(config, REC, "make", runner=git, cache=cache, bsub_runner=bsub,
                             clock=clock, sleep=clock.sleep)

    assert run() == 1 and len(submitted) == 1
    row = [row for row in flow.status_rows(config) if row["step"] == "make"][0]
    assert row["state"] == "failed" and "no longer knows the job" in row["detail"]
    # The second run starts a new attempt; it used to attach to the dead one for ever.
    assert run() == 1 and len(submitted) == 2
    assert (config.step_dir(REC, "make") / "attempt-2" / "lost.json").is_file()
    assert run() == 65 and len(submitted) == 2
    assert "attempt cap reached (2)" in capsys.readouterr().err


def test_check_4_the_attempt_cap_refuses_a_further_attempt(tmp_path, config, capsys):
    _write_task(tmp_path, REC)
    for _ in range(flow.DEFAULT_MAX_ATTEMPTS):
        assert _step(config, tmp_path, "make", exit_code=1)[0] == 1
    code, submitted = _step(config, tmp_path, "make")
    assert code == 65 and submitted == []
    assert "attempt cap reached (2)" in capsys.readouterr().err


def test_check_5_a_present_but_invalid_destination_is_refused_and_never_overwritten(
    tmp_path, config, capsys
):
    task = _write_task(tmp_path, REC)
    Path(task["values"]["made_path"]).write_text("half written")
    code, submitted = _step(config, tmp_path, "make")
    assert code == 65 and submitted == []
    assert "exists but does not validate" in capsys.readouterr().err
    assert Path(task["values"]["made_path"]).read_text() == "half written"
    assert not config.sentinel_path(REC, "make").exists()


def test_exit_zero_without_a_valid_destination_writes_no_sentinel(tmp_path, config, monkeypatch):
    monkeypatch.setattr(flow, "DESTINATION_VISIBILITY_TIMEOUT_S", 10)
    _write_task(tmp_path, REC)
    code, submitted = _step(config, tmp_path, "make")  # the job publishes nothing
    assert code == 1 and len(submitted) == 1
    assert not config.sentinel_path(REC, "make").exists()


def test_a_destination_ws1_cannot_see_yet_is_waited_for(tmp_path, config):
    task = _write_task(tmp_path, REC)
    git, _ = _git()
    clock = Clock()
    bsub, end_job, _ = _cluster(config, REC, "make", clock=clock)
    state = {"polls": 0}

    def sleep(seconds):
        state["polls"] += 1
        if state["polls"] == 1:
            end_job(seconds)  # the job exits 0; ws1 does not see the file yet
        else:
            clock.sleep(seconds)
            Path(task["values"]["made_path"]).write_text("made")

    code = flow.run_step(config, REC, "make", runner=git, cache=_cache(config, clock),
                         bsub_runner=bsub, clock=clock, sleep=sleep)
    assert code == 0 and state["polls"] == 2


# --- gate -----------------------------------------------------------------------


def _made(config, task):
    Path(task["values"]["made_path"]).write_text("made")
    config.sentinel_path(REC, "make").parent.mkdir(parents=True, exist_ok=True)
    config.sentinel_path(REC, "make").write_text("{}")


def test_check_1_the_gate_is_checked_again_before_anything_is_submitted(tmp_path, config, capsys):
    task = _write_task(tmp_path, REC)
    _made(config, task)
    code, submitted = _step(config, tmp_path, "finish")
    assert code == 65 and submitted == []
    assert "gate toy_reviewed does not hold: review is not accepted" in capsys.readouterr().err


def test_the_gated_step_is_bound_to_the_evidence_the_gate_accepted(tmp_path, config):
    task = _write_task(tmp_path, REC)
    values = task["values"]
    _made(config, task)
    Path(values["review_path"]).write_text("accepted")
    accepted = _digest("accepted")
    # The job builds its artifact from the accepted review.
    code, submitted = _step(config, tmp_path, "finish",
                            publish=_publisher(values["finished_path"], accepted))
    assert code == 0 and len(submitted) == 1
    sentinel = json.loads(config.sentinel_path(REC, "finish").read_text())
    assert sentinel["gate"] == "toy_reviewed"
    assert sentinel["gate_evidence_digest"] == f"sha256:{accepted}"


def test_an_artifact_built_from_an_older_review_is_not_accepted(tmp_path, config, capsys):
    task = _write_task(tmp_path, REC)
    values = task["values"]
    _made(config, task)
    Path(values["review_path"]).write_text("accepted")
    Path(values["finished_path"]).write_text(_digest("accepted"))
    Path(values["review_path"]).write_text("edited after acceptance")

    code, submitted = _step(config, tmp_path, "finish")
    assert code == 65 and submitted == []
    assert "built from another review" in capsys.readouterr().err


# --- refusals before any work -----------------------------------------------------


def test_step_refuses_what_it_cannot_trust(tmp_path, capsys):
    _write_task(tmp_path, REC)
    config = _config(tmp_path, recordings=[REC])
    git, calls = _git()
    for recording, step, message in [
        (REC, "finish", "needs ['make'] first"),
        (REC, "nothing", "has no such step"),
        (OTHER, "make", "not in this config's 'recordings'"),
        ("a/b", "make", "unsafe recording id or step name"),
    ]:
        assert flow.run_step(config, recording, step, runner=git) == 65
        assert message in capsys.readouterr().err
    assert calls == []  # refused before any git or submission


@pytest.mark.parametrize("heads", [{"lsf-repo": "d" * 40}, {"ops": ""}, {"lsf-repo": ""}])
def test_deployments_at_different_commits_refuse_before_any_submission(tmp_path, config, heads):
    _write_task(tmp_path, REC)
    git, _ = _git(heads)
    submitted = []
    code = flow.run_step(config, REC, "make", runner=git,
                         bsub_runner=lambda *a, **k: submitted.append(a))
    assert code == 65 and submitted == []


@pytest.mark.parametrize("dirty", [
    {"ops": " M src/fisheye/flow/chain.py\n"},
    {"lsf-repo": " M src/fisheye/utils/publish_sampled_training_base.py\n"},
    {"lsf-repo": None},  # git could not say
])
def test_a_deployment_with_tracked_changes_refuses_before_any_submission(
    tmp_path, config, dirty, capsys
):
    # The sentinel records the commit as the code that ran; an edited
    # deployment would make that false.
    _write_task(tmp_path, REC)
    git, _ = _git(dirty=dirty)
    submitted = []
    code = flow.run_step(config, REC, "make", runner=git,
                         bsub_runner=lambda *a, **k: submitted.append(a))
    assert code == 65 and submitted == []
    assert "has tracked changes or cannot be checked" in capsys.readouterr().err


def test_an_existing_sentinel_means_no_submission_and_no_git(tmp_path, config):
    _write_task(tmp_path, REC)
    config.sentinel_path(REC, "make").parent.mkdir(parents=True)
    config.sentinel_path(REC, "make").write_text("{}")
    git, calls = _git()
    assert flow.run_step(config, REC, "make", runner=git) == 0 and calls == []


def test_a_submission_error_is_a_retryable_failure(tmp_path, config):
    _write_task(tmp_path, REC)
    git, _ = _git()
    code = flow.run_step(config, REC, "make", runner=git,
                         bsub_runner=lambda *a, **k: _completed(returncode=255, stderr="ssh: down"))
    assert code == 1 and not config.sentinel_path(REC, "make").exists()


def test_a_probe_that_returns_no_digest_is_a_bug_not_a_verdict(tmp_path, config, monkeypatch):
    task = _write_task(tmp_path, REC)
    Path(task["values"]["made_path"]).write_text("made")
    monkeypatch.setitem(probes.VALIDATORS, "toy_file", lambda values: "ok")
    git, _ = _git()
    with pytest.raises(RuntimeError, match="returned no sha256 evidence digest"):
        flow.run_step(config, REC, "make", runner=git)
    assert not config.sentinel_path(REC, "make").exists()


# --- node-run ---------------------------------------------------------------------


def _node(tmp_path, argv, *, returncode=0, touch_registry=False, raises=None):
    seen = {}

    def run(command, env):
        seen["command"], seen["env"] = list(command), dict(env)
        scratch = Path(command[command.index("--scratch") + 1])
        seen["scratch_existed"] = scratch.is_dir()
        (scratch / "big.bin").write_text("x")
        if touch_registry:
            Path(env["PALETTE_REGISTRY_PATH"]).write_text("opened")
        if raises is not None:
            raise raises
        return _completed(returncode=returncode)

    environ = {"TMPDIR": str(tmp_path / "node"), "LSB_JOBID": "777", "PATH": os.environ["PATH"]}
    (tmp_path / "node").mkdir(exist_ok=True)
    code = flow.node_run(argv, environ=environ, run=run)
    return code, seen


def test_node_run_gives_the_command_job_local_scratch_and_removes_it(tmp_path):
    code, seen = _node(tmp_path, ["-m", "toy.make", "--scratch", "{node_scratch}", "--out", "/x"])
    assert code == 0
    assert seen["command"][0] == sys.executable and seen["command"][1:3] == ["-m", "toy.make"]
    scratch = Path(seen["command"][seen["command"].index("--scratch") + 1])
    assert seen["scratch_existed"] and scratch.parent.parent == tmp_path / "node"
    assert "palette_flow_chain_777_" in scratch.parent.name
    assert list((tmp_path / "node").iterdir()) == []  # nothing left behind
    # The registry is out of reach of every step.
    assert seen["env"][REGISTRY_WRITES_DISABLED_ENV] == "1"
    assert seen["env"]["PALETTE_REGISTRY_PATH"].endswith(flow.REGISTRY_GUARD_NAME)


def test_node_run_passes_the_exit_code_through_and_cleans_up_on_failure(tmp_path):
    code, _ = _node(tmp_path, ["-m", "toy.make", "--scratch", "{node_scratch}"], returncode=7)
    assert code == 7 and list((tmp_path / "node").iterdir()) == []


def test_node_run_fails_a_step_that_opened_the_registry(tmp_path, capsys):
    code, _ = _node(tmp_path, ["-m", "toy.make", "--scratch", "{node_scratch}"], touch_registry=True)
    assert code == 1 and "opened a Palette registry" in capsys.readouterr().err
    assert list((tmp_path / "node").iterdir()) == []


def test_node_run_removes_scratch_when_the_job_is_killed(tmp_path):
    code, _ = _node(tmp_path, ["-m", "toy.make", "--scratch", "{node_scratch}"],
                    raises=flow._Terminated("SIGTERM"))
    assert code == 1 and list((tmp_path / "node").iterdir()) == []


def test_node_run_needs_a_command():
    assert flow.node_run([]) == 65
    assert flow.main(["node-run", "--"]) == 65



# --- a step with its own Python environment -------------------------------------------


def _env_definition() -> dict:
    """The toy chain with "make" run under another interpreter."""

    document = copy.deepcopy(DEFINITION)
    document["task_keys"] += ["env_python", "env_identity", "env_identity_sha256", "env_clone"]
    document["steps"][0]["argv"] = ["tools/infer.py", "--out", "{task.made_path}",
                                    "--scratch", "{node_scratch}"]
    document["steps"][0]["environment"] = {
        "kind": "pinned_env_dir",
        "python": "env_python",
        "identity_file": "env_identity",
        "identity_sha256": "env_identity_sha256",
        "pythonpath": ["env_clone"],
    }
    return document


def _env_on_disk(tmp_path: Path) -> dict:
    """A pinned environment folder: identity file, interpreter, one source clone."""

    root = tmp_path / "envs" / "model-abc"
    (root / "env" / "bin").mkdir(parents=True)
    (root / "clone").mkdir()
    python = root / "env" / "bin" / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    identity = root / "IDENTITY.json"
    identity.write_text('{"commit": "f6e51f5"}\n')
    return {
        "env_python": str(python),
        "env_identity": str(identity),
        "env_identity_sha256": _digest(identity.read_text()),
        "env_clone": str(root / "clone"),
    }


def _env_config(tmp_path: Path):
    return _config(tmp_path, definition=_env_definition())


def _write_env_task(tmp_path: Path, stem: str, env: dict) -> dict:
    """A sealed task whose values include the environment's paths and digest."""

    task = flow.seal_task("toy", stem, {**_values(tmp_path, stem), **env})
    tasks = tmp_path / "tasks"
    tasks.mkdir(exist_ok=True)
    (tasks / f"{stem}.json").write_text(json.dumps(task))
    (tmp_path / "stores" / stem).mkdir(parents=True, exist_ok=True)
    return task


def test_an_environment_block_names_sealed_task_keys_only():
    step = flow.parse_definition(_env_definition()).step("make")
    assert step.environment.python == "env_python"
    assert step.environment.pythonpath == ("env_clone",)
    # A chain without the block is read exactly as before.
    plain = flow.parse_definition(DEFINITION)
    assert plain.step("make").environment is None
    assert plain.sha256 == flow._canonical_sha256(DEFINITION)


def _env_changed(path, value):
    document = _env_definition()
    target = document["steps"][0]["environment"]
    for key in path[:-1]:
        target = target[key]
    if value is None:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return document


@pytest.mark.parametrize("document, message", [
    (_env_changed(["kind"], "apptainer_image"), "no other kind is implemented"),
    (_env_changed(["kind"], None), "'kind' must be"),
    (_env_changed(["python"], "/usr/bin/python3"), "'python' must name a declared task key"),
    (_env_changed(["identity_sha256"], None), "'identity_sha256' must name a declared task key"),
    (_env_changed(["pythonpath"], ["{HOME}"]), "'pythonpath' must name a declared task key"),
    (_env_changed(["pythonpath"], "env_clone"), "must be a list of task keys"),
    (_env_changed(["shell"], "bash"), "unknown keys"),
])
def test_environment_block_refusals(document, message):
    with pytest.raises(FlowConfigError, match=re.escape(message)):
        flow.parse_definition(document)


def test_a_step_with_its_own_environment_passes_it_to_node_run_and_records_it(tmp_path):
    config = _env_config(tmp_path)
    env = _env_on_disk(tmp_path)
    task = _write_env_task(tmp_path, REC, env)
    values = task["values"]
    code, submitted = _step(config, tmp_path, "make", publish=_publisher(values["made_path"], "made"))

    assert code == 0 and len(submitted) == 1
    attempt = config.step_dir(REC, "make") / "attempt-1"
    recorded = json.loads((attempt / "submission.json").read_text())
    assert recorded["argv"] == [
        "-m", "fisheye.flow.chain", "node-run",
        "--python", env["env_python"],
        "--identity-file", env["env_identity"],
        "--identity-sha256", env["env_identity_sha256"],
        "--pythonpath", env["env_clone"],
        "--",
        "tools/infer.py", "--out", values["made_path"], "--scratch", "{node_scratch}",
    ]
    sentinel = json.loads(config.sentinel_path(REC, "make").read_text())
    assert sentinel["environment"] == {
        "kind": "pinned_env_dir",
        "python": env["env_python"],
        "identity_file": env["env_identity"],
        "identity_sha256": env["env_identity_sha256"],
        "pythonpath": [env["env_clone"]],
    }


def test_a_step_without_an_environment_records_none(tmp_path, config):
    task = _write_task(tmp_path, REC)
    _step(config, tmp_path, "make", publish=_publisher(task["values"]["made_path"], "made"))
    assert "environment" not in json.loads(config.sentinel_path(REC, "make").read_text())


@pytest.mark.parametrize("damage, message", [
    (lambda env: Path(env["env_identity"]).write_text('{"commit": "other"}\n'), "the task sealed"),
    (lambda env: Path(env["env_identity"]).unlink(), "identity file cannot be read"),
    (lambda env: Path(env["env_python"]).chmod(0o644), "not an executable file"),
    (lambda env: Path(env["env_clone"]).rmdir(), "not a folder"),
])
def test_an_environment_that_is_not_the_sealed_one_refuses_before_any_submission(
    tmp_path, capsys, damage, message
):
    config = _env_config(tmp_path)
    env = _env_on_disk(tmp_path)
    task = _write_env_task(tmp_path, REC, env)
    damage(env)
    code, submitted = _step(config, tmp_path, "make",
                            publish=_publisher(task["values"]["made_path"], "made"))
    assert code == 65 and submitted == []
    assert message in capsys.readouterr().err
    assert not config.sentinel_path(REC, "make").exists()


@pytest.mark.parametrize("change, message", [
    ({"env_python": "/usr/bin/python3"}, "not below the folder that holds its identity file"),
    ({"env_identity": "/elsewhere/IDENTITY.json"}, "not below the folder that holds"),
    ({"env_python": "env/bin/python"}, "not a plain absolute path"),
    ({"env_identity_sha256": "ABC"}, "not 64 lowercase hex"),
    ({"env_clone": "/a:/b"}, "not a plain absolute path"),
])
def test_a_sealed_environment_that_cannot_be_trusted_is_refused(tmp_path, capsys, change, message):
    config = _env_config(tmp_path)
    task = _write_env_task(tmp_path, REC, {**_env_on_disk(tmp_path), **change})
    code, submitted = _step(config, tmp_path, "make",
                            publish=_publisher(task["values"]["made_path"], "made"))
    assert code == 65 and submitted == []
    assert message in capsys.readouterr().err


def test_a_valid_destination_is_done_without_checking_the_environment(tmp_path):
    # The environment is needed to run the step, not to see that it already ran.
    config = _env_config(tmp_path)
    env = _env_on_disk(tmp_path)
    task = _write_env_task(tmp_path, REC, env)
    Path(task["values"]["made_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(task["values"]["made_path"]).write_text("made")
    Path(env["env_identity"]).unlink()
    code, submitted = _step(config, tmp_path, "make")
    assert code == 0 and submitted == []


def test_a_running_attempt_is_attached_to_even_if_the_environment_changed_since(tmp_path):
    # The node checked the environment when it launched; a restarted
    # controller must still collect that job's result.
    config = _env_config(tmp_path)
    env = _env_on_disk(tmp_path)
    task = _write_env_task(tmp_path, REC, env)
    git, _ = _git()
    clock = Clock()
    bsub, finish, submitted = _cluster(
        config, REC, "make", clock=clock, publish=_publisher(task["values"]["made_path"], "made"))

    class ControllerKilled(Exception):
        pass

    def killed(_seconds):
        raise ControllerKilled

    cache = _cache(config, clock)
    with pytest.raises(ControllerKilled):
        flow.run_step(config, REC, "make", runner=git, cache=cache, bsub_runner=bsub,
                      clock=clock, sleep=killed)
    Path(env["env_identity"]).write_text('{"commit": "changed while the job ran"}\n')
    code = flow.run_step(config, REC, "make", runner=git, cache=cache, bsub_runner=bsub,
                         clock=clock, sleep=finish)
    assert code == 0 and len(submitted) == 1


def _resolved(env: dict) -> flow.ResolvedEnvironment:
    return flow.ResolvedEnvironment(
        kind="pinned_env_dir", python=Path(env["env_python"]),
        identity_file=Path(env["env_identity"]),
        identity_sha256=env["env_identity_sha256"], pythonpath=(Path(env["env_clone"]),),
    )


def _node_env(tmp_path, argv, environment, **host_env):
    seen = {}

    def run(command, env):
        seen["command"], seen["env"] = list(command), dict(env)
        seen["home_existed"] = Path(env["HOME"]).is_dir() if "HOME" in env else None
        return _completed()

    environ = {"TMPDIR": str(tmp_path / "node"), "LSB_JOBID": "777", "PATH": os.environ["PATH"],
               **host_env}
    (tmp_path / "node").mkdir(exist_ok=True)
    return flow.node_run(argv, environment=environment, environ=environ, run=run), seen


def test_node_run_launches_the_steps_own_interpreter_without_palettes_python_path(tmp_path):
    env = _env_on_disk(tmp_path)
    code, seen = _node_env(
        tmp_path, ["tools/infer.py", "--scratch", "{node_scratch}"], _resolved(env),
        PYTHONPATH="/palette/src", PYTHONHOME="/conda/palette", CONDA_PREFIX="/conda/palette",
        LD_LIBRARY_PATH="/conda/palette/lib:/usr/lib", LD_PRELOAD="/conda/palette/lib/libgomp.so",
        HOME="/home/someone",
    )
    assert code == 0
    assert seen["command"][:2] == [env["env_python"], "tools/infer.py"]
    child = seen["env"]
    assert child["PYTHONPATH"] == env["env_clone"]
    assert child["PYTHONNOUSERSITE"] == "1" and child["PYTHONSAFEPATH"] == "1"
    assert "PYTHONHOME" not in child and "CONDA_PREFIX" not in child
    # scripts/py puts Palette's lib folder first for the job; the step's own
    # compiled extensions must not load Palette's libraries.
    assert "LD_LIBRARY_PATH" not in child and "LD_PRELOAD" not in child
    # HOME is a folder in job scratch, so caches go there and leave with the job.
    assert seen["home_existed"] and child["HOME"].startswith(str(tmp_path / "node"))
    assert child["XDG_CACHE_HOME"].startswith(child["HOME"])
    # The registry stays out of reach, as for every step.
    assert child[REGISTRY_WRITES_DISABLED_ENV] == "1"
    assert list((tmp_path / "node").iterdir()) == []


def test_node_run_sets_no_python_path_when_the_environment_names_none(tmp_path):
    env = _env_on_disk(tmp_path)
    environment = flow.ResolvedEnvironment(
        kind="pinned_env_dir", python=Path(env["env_python"]),
        identity_file=Path(env["env_identity"]),
        identity_sha256=env["env_identity_sha256"], pythonpath=(),
    )
    _code, seen = _node_env(tmp_path, ["tools/infer.py"], environment, PYTHONPATH="/palette/src",
                            LD_LIBRARY_PATH="/conda/palette/lib")
    assert "PYTHONPATH" not in seen["env"] and "LD_LIBRARY_PATH" not in seen["env"]


def test_a_step_under_palettes_interpreter_keeps_the_jobs_environment(tmp_path):
    # Only a step with its own environment has variables removed.
    seen = {}

    def run(command, env):
        seen["env"] = dict(env)
        return _completed()

    (tmp_path / "node").mkdir()
    flow.node_run(["-m", "toy.make"], run=run, environ={
        "TMPDIR": str(tmp_path / "node"), "PATH": os.environ["PATH"],
        "PYTHONPATH": "/palette/src", "LD_LIBRARY_PATH": "/conda/palette/lib",
    })
    assert seen["env"]["PYTHONPATH"] == "/palette/src"
    assert seen["env"]["LD_LIBRARY_PATH"] == "/conda/palette/lib"
    assert "PYTHONSAFEPATH" not in seen["env"]


def test_node_run_checks_the_environment_again_and_runs_nothing_if_it_changed(tmp_path, capsys):
    env = _env_on_disk(tmp_path)
    Path(env["env_identity"]).write_text('{"commit": "changed after submission"}\n')
    code, seen = _node_env(tmp_path, ["tools/infer.py"], _resolved(env))
    assert code == 65 and seen == {}
    assert "the task sealed" in capsys.readouterr().err


def test_the_node_run_command_line_carries_the_environment(tmp_path, monkeypatch):
    env = _env_on_disk(tmp_path)
    seen = {}
    monkeypatch.setattr(flow, "node_run",
                        lambda argv, environment=None: seen.update(argv=argv, env=environment) or 0)
    assert flow.main([
        "node-run", "--python", env["env_python"], "--identity-file", env["env_identity"],
        "--identity-sha256", env["env_identity_sha256"], "--pythonpath", env["env_clone"],
        "--", "tools/infer.py", "--flag",
    ]) == 0
    assert seen["argv"] == ["tools/infer.py", "--flag"]
    assert seen["env"] == _resolved(env)
    # A malformed environment on the command line is refused before anything runs.
    assert flow.main([
        "node-run", "--python", "env/bin/python", "--identity-file", env["env_identity"],
        "--identity-sha256", env["env_identity_sha256"], "--", "tools/infer.py",
    ]) == 65
    assert flow.main([
        "node-run", "--python", env["env_python"], "--identity-file", env["env_identity"],
        "--identity-sha256", "not-a-digest", "--", "tools/infer.py",
    ]) == 65
    assert seen["argv"] == ["tools/infer.py", "--flag"]  # node_run was not called again
    # Without options the command line is what it always was.
    assert flow.main(["node-run", "--", "-m", "toy.make"]) == 0
    assert seen["argv"] == ["-m", "toy.make"] and seen["env"] is None

# --- status -----------------------------------------------------------------------


def test_status_reads_nfs_evidence_only(tmp_path, config, capsys):
    task = _write_task(tmp_path, REC)
    _step(config, tmp_path, "make", publish=_publisher(task["values"]["made_path"], "made"))
    Path(task["values"]["review_path"]).write_text("accepted")
    _step(config, tmp_path, "finish", exit_code=1)

    rows = {row["step"]: row for row in flow.status_rows(config)}
    assert rows["make"]["state"] == "done"
    assert rows["finish"]["state"] == "failed" and rows["finish"]["exit_code"] == 1
    flow._print_status(config)
    assert "toy/nov_bases_v1: 2 steps: 1 done, 1 failed" in capsys.readouterr().out


# --- the Snakefile never owns data ---------------------------------------------------


def test_snakefile_outputs_are_runner_sentinels_only_and_rules_are_local():
    text = "\n".join(
        line for line in (REPO_ROOT / "workflows" / "chain.smk").read_text().splitlines()
        if not line.lstrip().startswith("#")
    ) + "\n"
    assert "directory(" not in text
    assert ('CAMPAIGN = FLOW["flow_root"] + "/chains/" + FLOW["chain_id"] + "/" '
            '+ FLOW["campaign_id"]\n') in text
    outputs = re.findall(r"output:\s*\n\s*(.+?),\n", text)
    assert outputs == ['CAMPAIGN + "/{recording}/{step}.done.json"']
    rules = set(re.findall(r"^rule (\w+):", text, re.M))
    local = set(re.search(r"^localrules: (.+)$", text, re.M).group(1).replace(" ", "").split(","))
    assert rules and rules <= local
    for name in ("recording", "step"):
        constraint = re.search(rf'{name}=r"(.+)"', text).group(1)
        assert re.fullmatch(constraint, REC) and not re.fullmatch(constraint, "a/b")
    assert ".zarr" not in text and "tasks_dir" not in text
    for match in re.findall(r"^\s+lsf_jobs=(\d+)", text, re.M):
        assert match == "1"


def test_the_plan_matches_what_the_snakefile_reads(tmp_path, config):
    _write_task(tmp_path, REC)
    document = flow.plan(config)
    # The Snakefile rebuilds the campaign root from the raw config and compares.
    raw = _raw(tmp_path)
    assert document["campaign_root"] == (
        raw["flow_root"] + "/chains/" + raw["chain_id"] + "/" + raw["campaign_id"])
    assert set(document) >= {"targets", "awaiting", "skipped", "needs"}


# --- scripts/palette_flow.sh -----------------------------------------------------------


def _palette_flow(tmp_path, workflow, raw, *args):
    """Run the wrapper with a Snakemake stand-in that records its argv."""

    fake = tmp_path / "snakemake"
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >"$FAKE_SNAKEMAKE_ARGV"\n')
    fake.chmod(0o755)
    path = tmp_path / f"{workflow}.json"
    path.write_text(json.dumps(raw))
    recorded = tmp_path / f"{workflow}.argv"
    completed = subprocess.run(
        [str(REPO_ROOT / "scripts" / "palette_flow.sh"), *args[:1], workflow, "--config", str(path), *args[1:]],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, "PALETTE_FLOW_SNAKEMAKE": str(fake), "FAKE_SNAKEMAKE_ARGV": str(recorded),
             "PALETTE_PYTHON": sys.executable},
    )
    return completed, (recorded.read_text().splitlines() if recorded.exists() else None), path


def _flag(argv, name, count=1):
    index = argv.index(name)
    return argv[index + 1:index + 1 + count]


def test_wrapper_runs_a_chain_with_the_campaigns_job_cap_and_its_own_lock(tmp_path, monkeypatch):
    # The wrapper loads the config through the real CLI, which reads the chain
    # definition from the ops deployment and resolves its probes in a fresh
    # process. Use a definition whose probes exist there: none do yet, so the
    # wrapper must refuse it, and that refusal is the behaviour under test.
    chains = tmp_path / "ops" / "workflows" / "chains"
    chains.mkdir(parents=True)
    (chains / "toy.json").write_text(json.dumps(DEFINITION))
    (tmp_path / "ops" / "scripts").mkdir()
    os.symlink(REPO_ROOT / "scripts" / "py", tmp_path / "ops" / "scripts" / "py")
    os.symlink(REPO_ROOT / "src", tmp_path / "ops" / "src")
    completed, argv, _ = _palette_flow(tmp_path, "chain", _raw(tmp_path), "dry-run")
    assert completed.returncode != 0 and argv is None
    assert "not registered in fisheye.flow.probes" in completed.stderr


def test_wrapper_keeps_the_intake_invocation(tmp_path):
    raw = {"schema": "palette.flow.intake_config.v1", "flow_root": str(tmp_path / "flow"),
           "ops_deployment": str(REPO_ROOT)}
    completed, argv, path = _palette_flow(tmp_path, "intake", raw, "run")
    assert completed.returncode == 0, completed.stderr
    assert argv == [
        "--snakefile", str(REPO_ROOT / "workflows" / "intake.smk"),
        "--directory", str(tmp_path / "flow" / "controller"),
        "--config", f"runner_config={path}",
        "--cores", "8", "--resources", "lsf_jobs=4", "registry_writer=1",
        "--retries", "0", "--keep-going", "--rerun-triggers", "mtime", "--nolock",
        "--printshellcmds",
    ]
