"""Workflow-runner provider behaviour slice: config, plan, done-only-from-a-valid-receipt."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from fisheye.flow import provider_behavior as flow
from fisheye.flow.config import FlowConfigError
from fisheye.flow.lsf import BjobsCache, write_json_atomic
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.utils import materialize_provider_behavior_chain as chain

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMIT = "c" * 40
REC = "2026-08-10T17-20-55Z_arena_1_goodbatbadbat"
OTHER = "2026-08-10T17-20-55Z_arena_2_goodbatbadbat"


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _raw(tmp_path: Path, **overrides) -> dict:
    raw = {
        "schema": flow.CONFIG_SCHEMA,
        "flow_root": str(tmp_path / "flow"),
        "campaign_id": "bbox_rerun_20261202_v1",
        "tasks_dir": str(tmp_path / "tasks"),
        "ops_deployment": str(tmp_path / "ops"),
        "lsf_repo": str(tmp_path / "lsf-repo"),
        "lsf": {"submit_host": "login1-citrus-poller", "poll_s": 60},
    }
    raw.update(overrides)
    return raw


def _sealed_task(tmp_path: Path, recording_id: str) -> dict:
    archive = (tmp_path / "recordings" / f"{recording_id}_analysis.zarr").resolve()
    archive.mkdir(parents=True, exist_ok=True)
    return chain.build_receipted_task({
        "recording_id": recording_id,
        "analysis_zarr": str(archive),
        "source_runs": {
            "position": {
                "run_path": "analysis/subject_position_runs/observation/position_bbox_v2",
                "manifest_sha256": "a" * 64,
            },
            "body_frame": "body_frame_v1",
            "stimulus": "stimulus_v1",
        },
        "output_runs": {
            "tracking": "tracking_v1",
            "motion": "motion_v1",
            "swim_bouts": "bouts_v1",
            "stimulus_epochs_v1": "epochs_v1",
            "stimulus_epochs_v2": "epochs_v2",
            "epoch_summary": "summary_v1",
        },
        "protocol_semantic_selection_run": "semantic_v2",
        "fps": 100.0,
        "arena_id": 0,
        "metric_disposition": chain.LINEAR_ONLY_DISPOSITION,
    })


def _write_task(tmp_path: Path, recording_id: str, *, stem: str | None = None) -> dict:
    task = _sealed_task(tmp_path, recording_id)
    tasks = tmp_path / "tasks"
    tasks.mkdir(exist_ok=True)
    (tasks / f"{stem or recording_id}.json").write_text(json.dumps(task))
    return task


def _receipt(task: dict) -> dict:
    stages = {}
    for name in chain.RECEIPT_STAGE_NAMES:
        stages[name] = {
            "status": "published" if name in ("motion", "swim_bouts") else "reused",
            "run_path": f"analysis/test_runs/{name}",
            **{field: canonical_json_sha256({"stage": name, "field": field})
               for field in chain.RECEIPT_STAGE_DIGEST_FIELDS[name]},
        }
    return chain.build_chain_receipt(task, stages, completed_at_utc="2026-12-02T12:00:00+00:00")


def _node_result(task: dict, receipt: dict | None, **overrides) -> dict:
    document = {
        "schema": flow.NODE_RESULT_SCHEMA,
        "verdict": True,
        "recording_id": task["recording_id"],
        "task_sha256": task["task_sha256"],
        "receipt_sha256": receipt["receipt_sha256"] if receipt else None,
        "hostname": "h07u06",
        "lsf_job_id": "4242",
        "stage_statuses": {},
    }
    document.update(overrides)
    return document


@pytest.fixture
def config(tmp_path):
    return flow.parse_config(_raw(tmp_path))


def _git(heads: dict[str, str] | None = None):
    """A runner answering ``git -C <deployment> rev-parse HEAD``."""

    calls = []

    def run(argv):
        calls.append(list(argv))
        assert argv[0] == "git" and argv[3:] == ["rev-parse", "HEAD"], argv
        head = (heads or {}).get(Path(argv[2]).name, COMMIT)
        return _completed(stdout=head + "\n") if head else _completed(returncode=128)

    return run, calls


def _cache(config, clock):
    """The shared bjobs cache with a stand-in query: tests never reach a login node."""

    return BjobsCache(config.lsf_state_dir, min_interval_s=300,
                      query=lambda: _completed(stdout="4242 PEND\n"), clock=clock)


def _job(config, recording_id, *, exit_code=0, document=None, receipt=None, clock=None):
    """A fake cluster: ``bsub`` records the submission, ``sleep`` ends the job."""

    attempt = config.recording_dir(recording_id) / "chain" / "attempt-1"
    submitted = []

    def bsub(command, cwd=None):
        submitted.append(command)
        return _completed(stdout="Job <4242> is submitted to queue <short>.\n")

    def sleep(seconds):
        if clock is not None:
            clock.sleep(seconds)
        if receipt is not None:
            write_json_atomic(attempt / "receipt.json", receipt)
        if document is not None:
            (attempt / "result.json").write_text(json.dumps(document))
        (attempt / "exit_code").write_text(f"{exit_code}\n")

    return bsub, sleep, submitted, attempt


# --- config -----------------------------------------------------------------


def test_config_layout_keeps_runner_state_apart_from_intake_and_tasks(tmp_path, config):
    flow_root = tmp_path / "flow"
    assert config.campaign_root == flow_root / "provider_behavior" / "bbox_rerun_20261202_v1"
    assert flow.sentinel_path(config, REC) == config.campaign_root / REC / "chain.done.json"
    assert config.lsf_state_dir == flow_root / "lsf"  # one bjobs budget with intake
    assert config.controller_dir == flow_root / "controller_provider_behavior" / config.campaign_id
    assert config.controller_dir != flow_root / "controller"  # intake's Snakemake directory
    assert config.controller_lock.name == "provider_behavior.bbox_rerun_20261202_v1.lock"
    assert config.recordings is None and config.max_concurrent_lsf_jobs == 20


@pytest.mark.parametrize("overrides, message", [
    ({"schema": "palette.flow.intake_config.v1"}, "config schema"),
    ({"campaign_id": "../escape"}, "campaign_id"),
    ({"campaign_id": None}, "campaign_id"),
    ({"recordings": []}, "recordings"),
    ({"recordings": ["a/b"]}, "recording id"),
    ({"recordings": [REC, REC]}, "twice"),
    ({"max_concurrent_lsf_jobs": 0}, "max_concurrent_lsf_jobs"),
    ({"lsf": {"submit_host": "login1", "bjobs_min_interval_s": 60}}, "bjobs_min_interval_s"),
    ({"lsf": None}, "'lsf' object"),
    ({"tasks_dir": "relative/tasks"}, "absolute"),
])
def test_config_refusals(tmp_path, overrides, message):
    with pytest.raises(FlowConfigError, match=message):
        flow.parse_config(_raw(tmp_path, **overrides))


def test_config_refuses_tasks_inside_runner_state_and_v1_state(tmp_path):
    with pytest.raises(FlowConfigError, match="tasks_dir"):
        flow.parse_config(_raw(tmp_path, tasks_dir=str(tmp_path / "flow" / "tasks")))
    with pytest.raises(FlowConfigError, match="v1 intake state"):
        flow.parse_config(_raw(tmp_path, flow_root=str(tmp_path / ".processing_state" / "flow")))


# --- plan -------------------------------------------------------------------


def test_plan_drives_every_sealed_task_and_skips_what_it_cannot_trust(tmp_path, config):
    _write_task(tmp_path, REC)
    _write_task(tmp_path, OTHER, stem="misnamed")  # stem differs from the sealed recording
    tampered = _sealed_task(tmp_path, "tampered")
    tampered["fps"] = 250.0  # breaks the seal
    (tmp_path / "tasks" / "tampered.json").write_text(json.dumps(tampered))
    unsealed = {**_sealed_task(tmp_path, "unsealed"), "schema_version": 3}
    unsealed.pop("task_sha256")
    unsealed.pop("arena_id")
    (tmp_path / "tasks" / "unsealed.json").write_text(json.dumps(unsealed))

    document = flow.plan(config)

    assert document["drive"] == [REC]
    assert document["max_concurrent_lsf_jobs"] == 20
    assert document["campaign_root"] == str(config.campaign_root)
    why = {item["recording_id"]: item["why"] for item in document["skipped"]}
    assert set(why) == {"misnamed", "tampered", "unsealed"}
    assert "file stem" in why["misnamed"]
    assert "task_sha256" in why["tampered"]
    assert "schema_version must be one of (4, 5)" in why["unsealed"]


def test_plan_allowlist_limits_the_drive_and_a_missing_task_refuses(tmp_path, capsys):
    _write_task(tmp_path, REC)
    _write_task(tmp_path, OTHER)
    canary = flow.parse_config(_raw(tmp_path, recordings=[OTHER], max_concurrent_lsf_jobs=4))
    document = flow.plan(canary)
    assert document["drive"] == [OTHER] and document["max_concurrent_lsf_jobs"] == 4

    missing = _raw(tmp_path, recordings=[OTHER, "no_such_recording"])
    with pytest.raises(flow.PlanRefused, match="no_such_recording"):
        flow.plan(flow.parse_config(missing))
    path = tmp_path / "runner.json"
    path.write_text(json.dumps(missing))
    assert flow.main(["plan", "--config", str(path)]) == 65
    captured = capsys.readouterr()
    assert captured.out == "" and "no_such_recording" in captured.err


# --- chain: Palette decides done ----------------------------------------------


def test_chain_writes_the_sentinel_only_after_ws1_validates_the_receipt(tmp_path, config):
    task = _write_task(tmp_path, REC)
    receipt = _receipt(task)
    clock = Clock()
    bsub, sleep, submitted, attempt = _job(
        config, REC, document=_node_result(task, receipt), receipt=receipt, clock=clock)
    git, _ = _git()
    validated = []

    def validate(source, *, expected_task_sha256):
        assert not flow.sentinel_path(config, REC).exists()  # never before validation
        validated.append((Path(source), expected_task_sha256))
        return chain.validate_chain_receipt(source, expected_task_sha256=expected_task_sha256)

    code = flow.chain_step(config, REC, runner=git, cache=_cache(config, clock), bsub_runner=bsub,
                           clock=clock, sleep=sleep, validate_receipt=validate)

    assert code == 0 and len(submitted) == 1
    assert validated == [(attempt / "receipt.json", task["task_sha256"])]
    sentinel = json.loads(flow.sentinel_path(config, REC).read_text())
    assert sentinel["schema"] == "palette.flow_job_done.v1"
    assert sentinel["workflow"] == "provider_behavior" and sentinel["recording_id"] == REC
    assert sentinel["campaign_id"] == config.campaign_id
    assert sentinel["task_sha256"] == task["task_sha256"]
    assert sentinel["receipt_sha256"] == receipt["receipt_sha256"]
    assert sentinel["receipt_path"] == str(attempt / "receipt.json")
    assert sentinel["attempt_dir"] == str(attempt)
    assert sentinel["deployment"] == str(config.lsf_repo)
    assert sentinel["deployment_commit"] == COMMIT and sentinel["lsf_job_id"] == "4242"
    assert sentinel["completed_at_utc"]


def test_chain_submits_the_node_run_command_from_the_lsf_deployment(tmp_path, config):
    _write_task(tmp_path, REC)
    git, _ = _git()
    submitted = []

    class Stop(Exception):
        pass

    def bsub(command, cwd=None):
        submitted.append(command)
        raise Stop

    with pytest.raises(Stop):
        flow.chain_step(config, REC, runner=git, bsub_runner=bsub)
    attempt = config.recording_dir(REC) / "chain" / "attempt-1"
    script = (attempt / "job.sh").read_text()
    assert f"cd {config.lsf_repo} " in script
    line = next(l for l in script.splitlines() if l.startswith("scripts/py "))
    argv = line.split(">")[0].split()
    assert argv[1:4] == ["-m", "fisheye.flow.provider_behavior", "node-run"]
    assert argv[argv.index("--task-json") + 1] == str(config.task_path(REC))
    assert argv[argv.index("--receipt-json") + 1] == str(attempt / "receipt.json")
    name = submitted[0][submitted[0].index("-J") + 1]
    assert name == f"palette_flow_pb_{config.campaign_id}_{REC}" and len(name) <= 120


def _run_chain(config, tmp_path, *, exit_code=0, document="ok", receipt="ok", mutate=None):
    task = _write_task(tmp_path, REC)
    good = _receipt(task)
    receipt_doc = good if receipt == "ok" else receipt
    result_doc = _node_result(task, good) if document == "ok" else document
    if mutate:
        mutate(result_doc, receipt_doc)
    clock = Clock()
    bsub, sleep, submitted, _ = _job(config, REC, exit_code=exit_code, document=result_doc,
                                     receipt=receipt_doc, clock=clock)
    git, _ = _git()
    code = flow.chain_step(config, REC, runner=git, cache=_cache(config, clock), bsub_runner=bsub,
                           clock=clock, sleep=sleep)
    return code, submitted


def test_exit_zero_with_no_receipt_writes_no_sentinel(tmp_path, config):
    code, submitted = _run_chain(config, tmp_path, receipt=None)
    assert code == 1 and len(submitted) == 1
    assert not flow.sentinel_path(config, REC).exists()


def test_exit_zero_with_a_tampered_receipt_writes_no_sentinel(tmp_path, config):
    def tamper(_result, receipt):
        receipt["stages"]["swim_bouts"]["run_path"] = "analysis/swim_bout_runs/another"

    code, _ = _run_chain(config, tmp_path, mutate=tamper)
    assert code == 1 and not flow.sentinel_path(config, REC).exists()


def test_exit_zero_with_another_tasks_receipt_writes_no_sentinel(tmp_path, config):
    other = _receipt(_sealed_task(tmp_path, OTHER))
    code, _ = _run_chain(config, tmp_path, receipt=other)
    assert code == 1 and not flow.sentinel_path(config, REC).exists()


@pytest.mark.parametrize("change", [
    {"verdict": False},
    {"recording_id": OTHER},
    {"task_sha256": "0" * 64},
    {"schema": "palette.intake.probe_import.v1"},
    {"receipt_sha256": "0" * 64},  # a valid receipt, but not the one the job reported
])
def test_exit_zero_without_a_true_matching_result_writes_no_sentinel(tmp_path, config, change):
    code, _ = _run_chain(config, tmp_path, mutate=lambda result, _receipt: result.update(change))
    assert code == 1 and not flow.sentinel_path(config, REC).exists()


def test_exit_zero_with_no_result_document_writes_no_sentinel(tmp_path, config):
    code, _ = _run_chain(config, tmp_path, document=None)
    assert code == 1 and not flow.sentinel_path(config, REC).exists()


def test_a_refused_job_is_refused_without_a_sentinel(tmp_path, config, capsys):
    refused = {"schema": flow.NODE_RESULT_SCHEMA, "verdict": False,
               "error": "refused: Existing tracking output binds another subject-position authority."}
    code, _ = _run_chain(config, tmp_path, exit_code=65, document=refused, receipt=None)
    assert code == 65 and not flow.sentinel_path(config, REC).exists()
    assert "binds another subject-position authority" in capsys.readouterr().err


def test_a_failed_job_is_retryable_without_a_sentinel(tmp_path, config):
    code, _ = _run_chain(config, tmp_path, exit_code=1, document=None, receipt=None)
    assert code == 1 and not flow.sentinel_path(config, REC).exists()


@pytest.mark.parametrize("heads", [
    {"lsf-repo": "d" * 40},          # the two deployments differ
    {"ops": None},                   # a deployment that is not a git checkout
])
def test_deployments_at_different_commits_refuse_before_any_submission(tmp_path, config, heads):
    _write_task(tmp_path, REC)
    git, _ = _git(heads)
    code = flow.chain_step(config, REC, runner=git,
                           bsub_runner=lambda *a, **k: pytest.fail("must not submit"))
    assert code == 65
    assert not (config.recording_dir(REC) / "chain").exists()


def test_an_existing_sentinel_means_no_submission_and_no_git(tmp_path, config):
    sentinel = flow.sentinel_path(config, REC)
    sentinel.parent.mkdir(parents=True)
    write_json_atomic(sentinel, {"schema": "palette.flow_job_done.v1"})
    code = flow.chain_step(config, REC,
                           runner=lambda argv: pytest.fail("must not run anything"),
                           bsub_runner=lambda *a, **k: pytest.fail("must not submit"))
    assert code == 0


def test_chain_refuses_a_task_it_cannot_trust_and_a_recording_outside_the_allowlist(tmp_path):
    _write_task(tmp_path, REC)
    _write_task(tmp_path, OTHER)
    no_submit = dict(runner=lambda argv: pytest.fail("must not run anything"),
                     bsub_runner=lambda *a, **k: pytest.fail("must not submit"))
    canary = flow.parse_config(_raw(tmp_path, recordings=[REC]))
    assert flow.chain_step(canary, OTHER, **no_submit) == 65
    config = flow.parse_config(_raw(tmp_path))
    assert flow.chain_step(config, "no_task_file", **no_submit) == 65
    assert flow.chain_step(config, "../escape", **no_submit) == 65
    task = json.loads(config.task_path(REC).read_text())
    task["output_runs"]["swim_bouts"] = "bouts_edited_after_sealing"
    config.task_path(REC).write_text(json.dumps(task))
    assert flow.chain_step(config, REC, **no_submit) == 65


def test_a_submission_error_is_a_retryable_failure(tmp_path, config):
    _write_task(tmp_path, REC)
    git, _ = _git()
    code = flow.chain_step(config, REC, runner=git,
                           bsub_runner=lambda *a, **k: _completed(returncode=255, stderr="ssh: down"))
    assert code == 1 and not flow.sentinel_path(config, REC).exists()


def test_controller_restart_attaches_to_the_running_job(tmp_path, config):
    task = _write_task(tmp_path, REC)
    receipt = _receipt(task)
    git, _ = _git()
    clock = Clock()
    bsub, finish, submitted, _ = _job(config, REC, document=_node_result(task, receipt),
                                      receipt=receipt, clock=clock)

    class ControllerKilled(Exception):
        pass

    def killed(_seconds):
        raise ControllerKilled

    cache = _cache(config, clock)
    with pytest.raises(ControllerKilled):
        flow.chain_step(config, REC, runner=git, cache=cache, bsub_runner=bsub, clock=clock, sleep=killed)
    assert flow.status_rows(config)[0]["state"] == "running"
    code = flow.chain_step(config, REC, runner=git, cache=cache, bsub_runner=bsub, clock=clock, sleep=finish)
    assert code == 0 and len(submitted) == 1  # attached, not resubmitted


# --- node-run -----------------------------------------------------------------


@pytest.fixture
def node(tmp_path, monkeypatch):
    task = _write_task(tmp_path, REC)
    base = tmp_path / "node-scratch"
    base.mkdir()
    seen = {}

    def materialize(loaded, *, scratch_root):
        seen["scratch"] = Path(scratch_root)
        # <TMPDIR>/<unique job dir>/chain
        assert seen["scratch"].is_dir() and seen["scratch"].parent.parent == base
        seen["registry_env"] = os.environ.get("PALETTE_REGISTRY_PATH")
        (seen["scratch"] / "partial").write_text("x")
        print("a library printing to stdout")  # must not reach the result document
        subprocess.run([sys.executable, "-c", "print('a child printing to stdout')"], check=True)
        return _receipt(loaded)

    monkeypatch.setattr(chain, "materialize_chain", materialize)
    environ = {"TMPDIR": str(base), "LSB_JOBID": "4242", "USER": "tester"}
    return task, tmp_path / "tasks" / f"{REC}.json", tmp_path / "attempt" / "receipt.json", environ, seen


def test_node_run_prints_exactly_one_result_document_and_removes_scratch(node, monkeypatch, capfd):
    task, task_json, receipt_json, environ, seen = node
    receipt_json.parent.mkdir()
    for name, value in environ.items():
        monkeypatch.setenv(name, value)

    code = flow.main(["node-run", "--task-json", str(task_json), "--receipt-json", str(receipt_json)])

    captured = capfd.readouterr()
    document = json.loads(captured.out)  # the whole of stdout is one JSON document
    assert code == 0 and document["verdict"] is True
    assert "printing to stdout" in captured.err and "printing to stdout" not in captured.out
    assert document["schema"] == flow.NODE_RESULT_SCHEMA
    assert document["recording_id"] == REC and document["task_sha256"] == task["task_sha256"]
    receipt = json.loads(receipt_json.read_text())
    assert document["receipt_sha256"] == receipt["receipt_sha256"]
    assert document["stage_statuses"]["swim_bouts"] == "published"
    assert document["stage_statuses"]["position"] == "reused"
    assert flow.node_result_ok(document, REC, task["task_sha256"])
    assert not seen["scratch"].exists()


def test_node_run_uses_tmpdir_and_reports_the_job(node):
    _task, task_json, receipt_json, environ, seen = node
    receipt_json.parent.mkdir()
    code, document = flow.node_run(task_json, receipt_json, environ=environ)
    assert code == 0 and document["lsf_job_id"] == "4242"
    assert seen["scratch"].parent.name.startswith("palette_flow_pb_4242_")
    assert not seen["scratch"].parent.exists()


def test_node_run_points_the_registry_at_a_guard_path_and_restores_it(node, monkeypatch):
    _task, task_json, receipt_json, environ, seen = node
    receipt_json.parent.mkdir()
    monkeypatch.setenv("PALETTE_REGISTRY_PATH", "/somewhere/else.sqlite")
    code, _document = flow.node_run(task_json, receipt_json, environ=environ)
    assert code == 0
    guard = Path(seen["registry_env"])
    assert guard.name == flow.REGISTRY_GUARD_NAME and guard.parent == seen["scratch"].parent
    assert os.environ["PALETTE_REGISTRY_PATH"] == "/somewhere/else.sqlite"


def test_node_run_fails_if_the_chain_opens_a_registry(node, monkeypatch):
    task, task_json, receipt_json, environ, seen = node
    receipt_json.parent.mkdir()

    def opens_registry(loaded, *, scratch_root):
        seen["scratch"] = Path(scratch_root)
        Path(os.environ["PALETTE_REGISTRY_PATH"]).write_text("sqlite")
        return _receipt(loaded)

    monkeypatch.setattr(chain, "materialize_chain", opens_registry)
    code, document = flow.node_run(task_json, receipt_json, environ=environ)
    assert code == 1 and document["verdict"] is False
    assert "opened a Palette registry" in document["error"]
    assert not receipt_json.exists() and not seen["scratch"].parent.exists()


def test_node_run_refusal_exits_65_with_a_false_verdict_and_removes_scratch(node, monkeypatch):
    _task, task_json, receipt_json, environ, seen = node
    receipt_json.parent.mkdir()

    def refuse(loaded, *, scratch_root):
        seen["scratch"] = Path(scratch_root)
        raise chain.ProviderBehaviorChainError("Existing tracking output binds another authority.")

    monkeypatch.setattr(chain, "materialize_chain", refuse)
    code, document = flow.node_run(task_json, receipt_json, environ=environ)
    assert code == 65 and document["verdict"] is False
    assert "binds another authority" in document["error"]
    assert document["recording_id"] == REC
    assert not seen["scratch"].exists() and not receipt_json.exists()


def test_node_run_crash_exits_1_with_a_document_and_removes_scratch(node, monkeypatch, capfd):
    _task, task_json, receipt_json, environ, seen = node
    receipt_json.parent.mkdir()

    def crash(loaded, *, scratch_root):
        seen["scratch"] = Path(scratch_root)
        raise OSError("Stale file handle")

    monkeypatch.setattr(chain, "materialize_chain", crash)
    code, document = flow.node_run(task_json, receipt_json, environ=environ)
    assert code == 1 and document["verdict"] is False
    assert document["error"] == "OSError: Stale file handle"
    assert "Traceback" in capfd.readouterr().err
    assert not seen["scratch"].exists()


def test_node_run_refuses_an_invalid_receipt_and_a_tampered_task(node, monkeypatch):
    task, task_json, receipt_json, environ, _seen = node
    receipt_json.parent.mkdir()
    monkeypatch.setattr(chain, "materialize_chain",
                        lambda loaded, *, scratch_root: {**_receipt(loaded), "status": "partial"})
    code, document = flow.node_run(task_json, receipt_json, environ=environ)
    assert code == 65 and document["verdict"] is False and document["receipt_sha256"] is None

    task_json.write_text(json.dumps({**task, "fps": 250.0}))
    code, document = flow.node_run(task_json, receipt_json, environ=environ)
    assert code == 65 and "task file rejected" in document["error"]


def test_node_scratch_prefers_tmpdir_and_fails_without_node_local_scratch(tmp_path, monkeypatch):
    assert flow.node_scratch_base({"TMPDIR": str(tmp_path)}) == tmp_path
    monkeypatch.setattr(Path, "is_dir", lambda self: False)
    with pytest.raises(RuntimeError, match="no node-local scratch"):
        flow.node_scratch_base({"TMPDIR": str(tmp_path / "gone"), "USER": "tester"})


# --- status -------------------------------------------------------------------


def test_status_reads_nfs_evidence_only(tmp_path, config, capsys):
    for name in ("done", "running", "refused", "died", "fresh"):
        _write_task(tmp_path, name)
    sentinel = flow.sentinel_path(config, "done")
    sentinel.parent.mkdir(parents=True)
    write_json_atomic(sentinel, {"schema": "palette.flow_job_done.v1"})

    def attempt(name):
        path = config.recording_dir(name) / "chain" / "attempt-1"
        path.mkdir(parents=True)
        write_json_atomic(path / "submission.json", {"job_id": "77", "submitted_at": 1.0})
        return path

    attempt("running")
    refused = attempt("refused")
    (refused / "result.json").write_text(json.dumps({"verdict": False, "error": "refused: bad seal"}))
    (refused / "exit_code").write_text("65\n")
    (attempt("died") / "lsf.out").write_text("TERM_MEMLIMIT\nResource usage summary:\n")
    config.lsf_state_dir.mkdir(parents=True)
    write_json_atomic(config.lsf_state_dir / "bjobs_cache.json",
                      {"fetched_at": 1.0, "ok": True, "jobs": {"77": "RUN"}})

    rows = {row["recording_id"]: row for row in flow.status_rows(config)}

    assert rows["done"]["state"] == "done"
    assert rows["running"]["state"] == "running" and "job 77 RUN" in rows["running"]["detail"]
    assert rows["refused"]["state"] == "failed" and rows["refused"]["exit_code"] == 65
    assert "bad seal" in rows["refused"]["detail"]
    assert rows["died"]["state"] == "failed" and "without an exit record" in rows["died"]["detail"]
    assert rows["fresh"]["state"] == "not started"

    path = tmp_path / "runner.json"
    path.write_text(json.dumps(_raw(tmp_path)))
    assert flow.main(["status", "--config", str(path)]) == 0
    assert "5 recordings: 1 done, 1 running, 2 failed, 1 not started" in capsys.readouterr().out


def test_status_shows_why_a_recorded_loss_failed(tmp_path, config):
    _write_task(tmp_path, "lost")
    attempt = config.recording_dir("lost") / "chain" / "attempt-1"
    attempt.mkdir(parents=True)
    write_json_atomic(attempt / "submission.json", {"job_id": "77", "submitted_at": 1.0})
    write_json_atomic(attempt / "lost.json", {
        "schema": "palette.flow.lsf_attempt_lost.v1", "job_id": "77", "lsf_state": "EXIT",
        "reason": "LSF reports EXIT but no exit record appeared",
        "jobs_fetched_at": 400.0, "recorded_at": 460.0})

    row = flow.status_rows(config)[0]
    assert row["state"] == "failed" and row["exit_code"] is None
    assert "LSF reports EXIT but no exit record appeared" in row["detail"]


# --- the Snakefile never owns data --------------------------------------------


def test_snakefile_outputs_are_runner_sentinels_only_and_rules_are_local():
    text = "\n".join(
        line for line in (REPO_ROOT / "workflows" / "provider_behavior.smk").read_text().splitlines()
        if not line.lstrip().startswith("#")
    ) + "\n"
    assert "directory(" not in text
    assert 'CAMPAIGN = FLOW["flow_root"] + "/provider_behavior/" + FLOW["campaign_id"]\n' in text
    outputs = re.findall(r"output:\s*\n\s*(.+?),\n", text)
    assert outputs == ['CAMPAIGN + "/{recording}/chain.done.json"']
    rules = set(re.findall(r"^rule (\w+):", text, re.M))
    local = set(re.search(r"^localrules: (.+)$", text, re.M).group(1).replace(" ", "").split(","))
    assert rules and rules <= local
    constraint = re.search(r'recording=r"(.+)"', text).group(1)
    assert re.fullmatch(constraint, REC) and not re.fullmatch(constraint, "a/b")
    assert "_analysis.zarr" not in text and "tasks_dir" not in text
    for match in re.findall(r"^\s+lsf_jobs=(\d+)", text, re.M):
        assert match == "1"


# --- scripts/palette_flow.sh ---------------------------------------------------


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


def test_wrapper_runs_provider_behavior_with_the_configs_job_cap(tmp_path):
    raw = _raw(tmp_path, ops_deployment=str(REPO_ROOT), max_concurrent_lsf_jobs=7)
    completed, argv, path = _palette_flow(tmp_path, "provider_behavior", raw, "dry-run", "--quiet")
    assert completed.returncode == 0, completed.stderr
    flow_root = tmp_path / "flow"
    assert _flag(argv, "--snakefile") == [str(REPO_ROOT / "workflows" / "provider_behavior.smk")]
    directory = flow_root / "controller_provider_behavior" / raw["campaign_id"]
    assert _flag(argv, "--directory") == [str(directory)] and directory.is_dir()
    assert _flag(argv, "--config") == [f"runner_config={path}"]
    assert _flag(argv, "--cores") == ["7"]
    assert _flag(argv, "--resources", 2) == ["lsf_jobs=7", "--retries"]  # no registry_writer here
    for flag in ("--keep-going", "--nolock", "--printshellcmds", "--dry-run", "--quiet"):
        assert flag in argv
    assert _flag(argv, "--retries") == ["0"] and _flag(argv, "--rerun-triggers") == ["mtime"]
    assert (flow_root / "controller" / f"provider_behavior.{raw['campaign_id']}.lock").is_file()
    assert not (flow_root / "controller" / "intake.lock").exists()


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
    assert (tmp_path / "flow" / "controller" / "intake.lock").is_file()


def test_wrapper_refuses_unknown_workflows_bad_configs_and_provider_pin_check(tmp_path):
    raw = _raw(tmp_path, ops_deployment=str(REPO_ROOT))
    completed, argv, _ = _palette_flow(tmp_path, "analysis", raw, "run")
    assert completed.returncode == 2 and argv is None and "unknown workflow" in completed.stderr
    completed, argv, _ = _palette_flow(tmp_path, "provider_behavior", raw, "pin-check")
    assert completed.returncode == 2 and argv is None
    bad = _raw(tmp_path, ops_deployment=str(REPO_ROOT), campaign_id="../escape")
    completed, argv, _ = _palette_flow(tmp_path, "provider_behavior", bad, "run")
    assert completed.returncode != 0 and argv is None and "campaign_id" in completed.stderr
