from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts import ci_required as gate

ROOT = Path(__file__).resolve().parents[3]
SHA = "a" * 40
MERGE_SHA = "b" * 40
BASE_SHA = "c" * 40
TREE_SHA = "d" * 40


@pytest.fixture
def context():
    return gate.Context("jmdelahanty/palette", 42, 1, SHA, MERGE_SHA, "pull_request")


@pytest.fixture
def run(context):
    return {
        "id": context.run_id,
        "run_attempt": context.attempt,
        "head_sha": context.head_sha,
        "event": context.event,
        "path": ".github/workflows/ci.yml",
        "repository": {"full_name": context.repository},
    }


@pytest.fixture
def jobs(context):
    return [
        {
            "id": index + 100,
            "run_id": context.run_id,
            "run_attempt": context.attempt,
            "head_sha": context.head_sha,
            "workflow_name": "CI",
            "name": name,
            "status": "completed",
            "conclusion": "success",
        }
        for index, name in enumerate((*gate.required_names(), gate.MODE_JOB_NAME))
    ]


@pytest.fixture
def needs():
    return {
        name: {"result": "success"}
        for name in (*gate.SINGLE_JOBS, "tests", gate.MODE_JOB)
    }


def test_exact_success_inventory_passes(context, run, jobs, needs):
    gate.validate_needs(needs)
    gate.validate_run(run, context)
    gate.validate_jobs(jobs, context)
    assert len(gate.required_names()) == 23


def test_workflow_dispatch_context_requires_the_same_tested_commit():
    gate.Context("jmdelahanty/palette", 42, 1, SHA, SHA, "workflow_dispatch")
    with pytest.raises(gate.GateError, match="Workflow-dispatch head and tested"):
        gate.Context(
            "jmdelahanty/palette",
            42,
            1,
            SHA,
            MERGE_SHA,
            "workflow_dispatch",
        )


@pytest.mark.parametrize(
    "conclusion",
    [
        "failure",
        "skipped",
        "cancelled",
        "timed_out",
        "neutral",
        "stale",
        "action_required",
        "startup_failure",
        None,
        "",
    ],
)
@pytest.mark.parametrize("index", [0, 7, 22, 23])
def test_non_success_is_blocking_even_when_needs_says_success(
    context,
    jobs,
    needs,
    conclusion,
    index,
):
    gate.validate_needs(needs)
    jobs[index]["conclusion"] = conclusion
    with pytest.raises(gate.GateError, match="not successful"):
        gate.validate_jobs(jobs, context)


@pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", None])
def test_success_requires_completed_status(context, jobs, status):
    jobs[0]["status"] = status
    with pytest.raises(gate.GateError, match="not successful"):
        gate.validate_jobs(jobs, context)


@pytest.mark.parametrize("index", range(24))
def test_every_required_job_must_exist(context, jobs, index):
    del jobs[index]
    with pytest.raises(gate.GateError, match="Missing required jobs"):
        gate.validate_jobs(jobs, context)


def test_collapsed_skipped_matrix_does_not_count_as_sixteen_shards(context, jobs):
    jobs = jobs[:7] + [
        {**jobs[7], "name": "non-gpu tests (shard)", "conclusion": "skipped"},
        jobs[23],
    ]
    with pytest.raises(gate.GateError):
        gate.validate_jobs(jobs, context)


@pytest.mark.parametrize(
    "change",
    [
        {"run_id": 43},
        {"run_attempt": 0},
        {"run_attempt": 2},
        {"run_attempt": True},
        {"run_id": "42"},
        {"head_sha": "c" * 40},
        {"head_sha": MERGE_SHA},
        {"workflow_name": "unrelated"},
        {"id": None},
    ],
)
def test_foreign_or_malformed_job_evidence_fails(context, jobs, change):
    jobs[0].update(change)
    with pytest.raises(gate.GateError):
        gate.validate_jobs(jobs, context)


def test_duplicate_names_and_ids_fail(context, jobs):
    with pytest.raises(gate.GateError, match="Duplicate"):
        gate.validate_jobs(jobs + [{**jobs[0], "id": 999}], context)
    jobs[1]["id"] = jobs[0]["id"]
    with pytest.raises(gate.GateError, match="Duplicate"):
        gate.validate_jobs(jobs, context)


def test_unexpected_jobs_fail(context, jobs):
    with pytest.raises(gate.GateError, match="Unexpected"):
        gate.validate_jobs(
            jobs + [{**jobs[0], "name": "new check", "id": 999}], context
        )


@pytest.mark.parametrize(
    "status", ["in_progress", "queued", "waiting", "pending", "requested"]
)
def test_running_gate_is_not_its_own_prerequisite(context, jobs, status):
    # The jobs API can lag and still report the executing gate as queued.
    current = {
        **jobs[0],
        "name": "ci-required",
        "id": 999,
        "status": status,
        "conclusion": None,
    }
    gate.validate_jobs(jobs + [current], context)
    with pytest.raises(gate.GateError, match="Duplicate"):
        gate.validate_jobs(jobs + [current, {**current, "id": 1000}], context)


def test_previous_terminal_gate_success_cannot_substitute_for_current_evidence(
    context, jobs
):
    previous = {**jobs[0], "name": "ci-required", "id": 999}
    with pytest.raises(gate.GateError, match="Unexpected terminal gate state"):
        gate.validate_jobs(jobs + [previous], context)


@pytest.mark.parametrize(
    "status, conclusion",
    [
        ("completed", "failure"),
        ("completed", None),
        ("in_progress", "success"),
        ("queued", "cancelled"),
        (None, None),
        ("unknown", None),
    ],
)
def test_gate_record_must_be_non_terminal(context, jobs, status, conclusion):
    gate_job = {
        **jobs[0],
        "name": "ci-required",
        "id": 999,
        "status": status,
        "conclusion": conclusion,
    }
    with pytest.raises(gate.GateError, match=r"Unexpected terminal gate state \("):
        gate.validate_jobs(jobs + [gate_job], context)


@pytest.mark.parametrize("result", ["failure", "skipped", "cancelled", None])
def test_upstream_failure_or_skip_fails(needs, result):
    needs["generated-artifacts"]["result"] = result
    needs["tests"]["result"] = "skipped"
    with pytest.raises(gate.GateError, match="Dependencies not successful"):
        gate.validate_needs(needs)


@pytest.mark.parametrize("change", ["missing", "extra", "malformed"])
def test_needs_inventory_is_exact(needs, change):
    if change == "missing":
        del needs["tests"]
    elif change == "extra":
        needs["new-job"] = {"result": "success"}
    else:
        needs["tests"] = "success"
    with pytest.raises(gate.GateError):
        gate.validate_needs(needs)


@pytest.mark.parametrize(
    "change",
    [
        {"id": 43},
        {"run_attempt": 2},
        {"head_sha": "c" * 40},
        {"run_attempt": True},
        {"id": "42"},
        {"event": "pull_request_target"},
        {"path": ".github/workflows/other.yml"},
        {"repository": {"full_name": "other/palette"}},
    ],
)
def test_run_identity_is_bound_to_invocation(context, run, change):
    run.update(change)
    with pytest.raises(gate.GateError, match="Run identity mismatch"):
        gate.validate_run(run, context)


def test_full_rerun_passes_but_partial_or_mixed_attempts_fail(context, run, jobs):
    rerun = gate.Context(context.repository, 42, 2, SHA, MERGE_SHA, "pull_request")
    run["run_attempt"] = 2
    for job in jobs:
        job["run_attempt"] = 2
    gate.validate_run(run, rerun)
    gate.validate_jobs(jobs, rerun)
    with pytest.raises(gate.GateError, match="Re-run all jobs"):
        gate.validate_jobs(jobs[7:], rerun)
    jobs[0]["run_attempt"] = 1
    with pytest.raises(gate.GateError, match="Re-run all jobs"):
        gate.validate_jobs(jobs, rerun)


def test_paginated_api_evidence_is_complete(context, jobs):
    pages = [
        {"total_count": 24, "jobs": jobs[:10]},
        {"total_count": 24, "jobs": jobs[10:]},
    ]
    assert gate.jobs_from_pages(pages) == jobs
    gate.validate_jobs(gate.jobs_from_pages(pages), context)


@pytest.mark.parametrize(
    "pages",
    [
        [],
        {},
        [{"total_count": 2, "jobs": []}],
        [{"total_count": 0, "jobs": {}}],
        [{"jobs": []}],
        [{"total_count": 0, "jobs": []}, {"total_count": 1, "jobs": []}],
    ],
)
def test_incomplete_or_malformed_pages_fail(pages):
    with pytest.raises(gate.GateError):
        gate.jobs_from_pages(pages)


@pytest.fixture
def event_path(tmp_path):
    path = tmp_path / "event.json"
    path.write_text(
        json.dumps(
            {
                "number": 7,
                "repository": {"full_name": "jmdelahanty/palette"},
                "pull_request": {
                    "number": 7,
                    "merge_commit_sha": MERGE_SHA,
                    "base": {"ref": "main", "sha": BASE_SHA},
                    "head": {"ref": "feature", "sha": SHA},
                },
            }
        )
    )
    return path


@pytest.fixture
def environ(needs, event_path):
    return {
        "GITHUB_REPOSITORY": "jmdelahanty/palette",
        "GITHUB_RUN_ID": "42",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SHA": MERGE_SHA,
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_REF": "refs/pull/7/merge",
        "CI_REQUIRED_HEAD_SHA": SHA,
        "CI_REQUIRED_NEEDS": json.dumps(needs),
        "CI_REQUIRED_MODE": "full",
    }


def test_cli_reads_exact_attempt_and_checks_checkout(
    monkeypatch,
    environ,
    run,
    jobs,
    capsys,
):
    requests = []

    def fake_command(args, **kwargs):
        requests.append(args)
        if args[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, MERGE_SHA + "\n", "")
        if args[:3] == ["git", "cat-file", "-p"]:
            return subprocess.CompletedProcess(
                args,
                0,
                f"tree {TREE_SHA}\nparent {BASE_SHA}\nparent {SHA}\n\nmessage\n",
                "",
            )
        payload = (
            [{"total_count": len(jobs), "jobs": jobs}] if "--slurp" in args else run
        )
        return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")

    monkeypatch.setattr(gate.subprocess, "run", fake_command)
    assert gate.main(environ) == 0
    assert [args[-1] for args in requests if args[0] == "gh"] == [
        "repos/jmdelahanty/palette/actions/runs/42",
        "repos/jmdelahanty/palette/actions/runs/42/attempts/1/jobs?per_page=100",
        "repos/jmdelahanty/palette/actions/runs/42",
    ]
    assert ["git", "rev-parse", "HEAD"] in requests
    assert ["git", "cat-file", "-p", "HEAD"] in requests
    output = capsys.readouterr().out.splitlines()
    records = [line for line in output if line.startswith("ci-required-attestation: ")]
    assert len(records) == 1
    evidence = json.loads(records[0].split(": ", maxsplit=1)[1])
    assert evidence == {
        "schema": gate.ATTESTATION_SCHEMA,
        "repository": "jmdelahanty/palette",
        "workflow_path": ".github/workflows/ci.yml",
        "event": "pull_request",
        "run_id": 42,
        "run_attempt": 1,
        "candidate_head_sha": SHA,
        "tested_sha": MERGE_SHA,
        "tested_tree_sha": TREE_SHA,
        "tested_parent_shas": [BASE_SHA, SHA],
        "pull_request": {
            "number": 7,
            "base_ref": "main",
            "base_sha": BASE_SHA,
            "head_ref": "feature",
            "head_sha": SHA,
        },
    }


def test_run_attempt_rollover_fails(monkeypatch, environ, run, jobs):
    calls = 0

    def api(path, *, paginate=False):
        nonlocal calls
        calls += 1
        if paginate:
            return [{"total_count": len(jobs), "jobs": jobs}]
        return run if calls == 1 else {**run, "run_attempt": 2}

    monkeypatch.setattr(gate, "api_json", api)
    monkeypatch.setattr(gate, "checked_out_sha", lambda: MERGE_SHA)
    assert gate.main(environ) == 1


def test_wrong_checkout_fails_before_api(monkeypatch, environ):
    monkeypatch.setattr(gate, "checked_out_sha", lambda: SHA)
    monkeypatch.setattr(gate, "api_json", lambda *a, **k: pytest.fail("unexpected API"))
    assert gate.main(environ) == 1


def test_pull_request_attestation_rejects_wrong_merge_parent():
    context = gate.Context(
        "jmdelahanty/palette",
        42,
        1,
        SHA,
        MERGE_SHA,
        "pull_request",
    )
    payload = {
        "number": 7,
        "repository": {"full_name": context.repository},
        "pull_request": {
            "number": 7,
            "merge_commit_sha": MERGE_SHA,
            "base": {"ref": "main", "sha": BASE_SHA},
            "head": {"ref": "feature", "sha": SHA},
        },
    }
    with pytest.raises(gate.GateError, match="parents"):
        gate.build_attestation(
            context,
            payload,
            gate.CommitIdentity(TREE_SHA, ("e" * 40, SHA)),
            "refs/pull/7/merge",
        )


def test_workflow_dispatch_attestation_is_exact_main_fallback():
    context = gate.Context(
        "jmdelahanty/palette",
        42,
        1,
        SHA,
        SHA,
        "workflow_dispatch",
    )
    payload = {"repository": {"full_name": context.repository}}
    evidence = gate.build_attestation(
        context,
        payload,
        gate.CommitIdentity(TREE_SHA, (BASE_SHA,)),
        "refs/heads/main",
    )
    assert evidence["pull_request"] is None
    assert evidence["tested_sha"] == SHA
    with pytest.raises(gate.GateError, match="must run on main"):
        gate.build_attestation(
            context,
            payload,
            gate.CommitIdentity(TREE_SHA, (BASE_SHA,)),
            "refs/heads/feature",
        )


@pytest.mark.parametrize(
    "change",
    [
        ("repository", {"full_name": "other/palette"}),
        ("number", 0),
        ("base_sha", "short"),
        ("head_sha", "e" * 40),
    ],
)
def test_pull_request_attestation_rejects_malformed_or_conflicting_event(change):
    context = gate.Context(
        "jmdelahanty/palette",
        42,
        1,
        SHA,
        MERGE_SHA,
        "pull_request",
    )
    payload = {
        "number": 7,
        "repository": {"full_name": context.repository},
        "pull_request": {
            "number": 7,
            "merge_commit_sha": MERGE_SHA,
            "base": {"ref": "main", "sha": BASE_SHA},
            "head": {"ref": "feature", "sha": SHA},
        },
    }
    key, value = change
    if key == "repository":
        payload[key] = value
    elif key == "number":
        payload[key] = value
        payload["pull_request"][key] = value
    elif key == "base_sha":
        payload["pull_request"]["base"]["sha"] = value
    elif key == "head_sha":
        payload["pull_request"]["head"]["sha"] = value
    with pytest.raises(gate.GateError):
        gate.build_attestation(
            context,
            payload,
            gate.CommitIdentity(TREE_SHA, (BASE_SHA, SHA)),
            "refs/pull/7/merge",
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("GITHUB_RUN_ID", ""),
        ("GITHUB_RUN_ATTEMPT", "0"),
        ("GITHUB_REPOSITORY", "../other/path"),
        ("GITHUB_SHA", "short"),
        ("CI_REQUIRED_HEAD_SHA", ""),
        ("GITHUB_EVENT_NAME", "push"),
        ("CI_REQUIRED_NEEDS", "invalid json"),
    ],
)
def test_invalid_invocation_fails_closed(environ, key, value):
    environ[key] = value
    assert gate.main(environ) == 1


def test_missing_environment_fails_closed(capsys):
    assert gate.main({}) == 1
    assert "ci-required: FAIL" in capsys.readouterr().err


def test_malformed_api_json_fails_closed(monkeypatch):
    monkeypatch.setattr(gate, "command_output", lambda args: "not JSON")
    with pytest.raises(gate.GateError, match="Malformed GitHub API JSON"):
        gate.api_json("repos/jmdelahanty/palette/actions/runs/42")


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CalledProcessError(1, "gh", stderr="secret must not be printed"),
        subprocess.TimeoutExpired("gh", 60),
        FileNotFoundError("gh"),
    ],
)
def test_api_errors_fail_closed_without_leaking_output(monkeypatch, failure, capsys):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(gate.subprocess, "run", fail)
    with pytest.raises(gate.GateError) as error:
        gate.api_json("repos/jmdelahanty/palette/actions/runs/42")
    assert "secret" not in str(error.value)
    assert "secret" not in capsys.readouterr().err


def _fast_only_jobs(context, jobs, conclusion, status="completed"):
    return [
        {
            **jobs[0],
            "id": 900 + index,
            "name": name,
            "status": status,
            "conclusion": conclusion,
        }
        for index, name in enumerate(
            (
                "ci-fast",
                "fast tests (part 0)",
                "fast tests (part)",
                "fast tests (part ${{ matrix.part }})",
                "fast-tests",
            )
        )
    ]


def test_full_run_accepts_skipped_fast_only_jobs(context, jobs):
    gate.validate_jobs(jobs + _fast_only_jobs(context, jobs, "skipped"), context)
    # Not yet resolved to skipped when the gate reads the inventory.
    gate.validate_jobs(jobs + _fast_only_jobs(context, jobs, None, "queued"), context)
    # They are optional: a full run without them is the same evidence.
    gate.validate_jobs(jobs, context)


@pytest.mark.parametrize("conclusion", ["success", "failure", "cancelled", "neutral"])
def test_fast_only_job_that_ran_in_a_full_run_fails(context, jobs, conclusion):
    with pytest.raises(gate.GateError, match="Fast-only job ran in a full run"):
        gate.validate_jobs(jobs + _fast_only_jobs(context, jobs, conclusion), context)


def test_skipped_fast_only_jobs_never_replace_a_required_job(context, jobs):
    with pytest.raises(gate.GateError, match="Missing required jobs"):
        gate.validate_jobs(
            jobs[:-1] + _fast_only_jobs(context, jobs, "skipped"), context
        )


@pytest.mark.parametrize(
    "name", ["fast", "ci-fast 2", "non-gpu fast tests", "Fast tests (part 0)"]
)
def test_only_the_named_fast_jobs_are_tolerated(context, jobs, name):
    extra = {**jobs[0], "id": 999, "name": name, "conclusion": "skipped"}
    with pytest.raises(gate.GateError, match="Unexpected"):
        gate.validate_jobs(jobs + [extra], context)


def test_fast_run_fails_first_with_the_one_line_reason(environ, monkeypatch, capsys):
    def no_commands(args, **kwargs):
        raise AssertionError(f"a fast run must fail before running {args}")

    monkeypatch.setattr(gate.subprocess, "run", no_commands)
    environ["CI_REQUIRED_MODE"] = "fast"
    # Even with every dependency reported successful.
    assert gate.main(environ) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == (
        "ci-required: FAIL: fast run: this is not merge evidence; merge goes "
        "through a batch branch or the ci-full label"
    )


@pytest.mark.parametrize("mode", ["", "FULL", "full ", "fast-ish", "true", "null"])
def test_unknown_mode_fails_closed(environ, mode, capsys):
    environ["CI_REQUIRED_MODE"] = mode
    assert gate.main(environ) == 1
    assert "mode is missing or unknown" in capsys.readouterr().err


def test_missing_mode_fails_closed(environ):
    del environ["CI_REQUIRED_MODE"]
    assert gate.main(environ) == 1


def test_mode_job_is_a_required_success(context, jobs, needs):
    assert (gate.MODE_JOB, gate.MODE_JOB_NAME) == ("ci-mode", "ci mode")
    assert gate.MODE_JOB_NAME not in gate.required_names()
    needs["ci-mode"]["result"] = "failure"
    with pytest.raises(gate.GateError, match="Dependencies not successful: ci-mode"):
        gate.validate_needs(needs)
    mode_job = next(job for job in jobs if job["name"] == "ci mode")
    mode_job["conclusion"] = "skipped"
    with pytest.raises(gate.GateError, match="not successful"):
        gate.validate_jobs(jobs, context)


def test_workflow_inventory_and_wiring_cannot_drift():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    assert set(jobs) == {
        *gate.SINGLE_JOBS,
        gate.MODE_JOB,
        "tests",
        "ci-required",
        "fast-tests",
        "ci-fast",
    }
    assert jobs[gate.MODE_JOB]["name"] == gate.MODE_JOB_NAME
    assert gate.is_fast_only_job(jobs["ci-fast"]["name"])
    assert gate.is_fast_only_job(jobs["fast-tests"]["name"])
    # The shards run only in a full run, the fast jobs only outside one, and
    # the mode is the single thing that decides it.
    assert jobs["tests"]["if"] == "needs.ci-mode.outputs.mode == 'full'"
    assert jobs["fast-tests"]["if"] == "needs.ci-mode.outputs.mode == 'fast'"
    assert jobs["ci-fast"]["if"] == "always() && needs.ci-mode.outputs.mode != 'full'"
    assert "ci-mode" in jobs["tests"]["needs"]
    assert "generated-artifacts" in jobs["tests"]["needs"]
    assert "if" not in jobs["ci-mode"] and "needs" not in jobs["ci-mode"]
    for name in gate.SINGLE_JOBS:
        # No static check or collection job depends on the mode.
        assert "if" not in jobs[name] and "needs" not in jobs[name]
    assert set(jobs["ci-fast"]["needs"]) == {
        *gate.SINGLE_JOBS,
        gate.MODE_JOB,
        "fast-tests",
    }
    assert {key: jobs[key]["name"] for key in gate.SINGLE_JOBS} == gate.SINGLE_JOBS
    assert jobs["tests"]["name"] == "non-gpu tests (shard ${{ matrix.shard }})"
    assert jobs["tests"]["strategy"] == {
        "fail-fast": False,
        "matrix": {"shard": list(range(gate.SHARD_COUNT))},
    }
    terminal = jobs["ci-required"]
    assert terminal["name"] == "ci-required"
    assert terminal["if"] == "always()"
    assert set(terminal["needs"]) == {*gate.SINGLE_JOBS, "tests", gate.MODE_JOB}
    assert len(terminal["needs"]) == len(gate.SINGLE_JOBS) + 2
    assert terminal["permissions"] == {"actions": "read", "contents": "read"}
    assert terminal["timeout-minutes"] <= 10
    assert terminal["env"]["PALETTE_PYTHON"] == "python"
    for job in jobs.values():
        assert job.get("continue-on-error", False) is False
        for step in job["steps"]:
            assert step.get("continue-on-error", False) is False
            if step.get("uses", "").startswith("actions/checkout@"):
                assert "ref" not in step.get("with", {})
    checkout = terminal["steps"][0]
    assert checkout["uses"] == "actions/checkout@v4"
    assert checkout["with"] == {"persist-credentials": False}
    verify = terminal["steps"][-1]
    assert "if" not in verify
    assert verify["run"] == "scripts/py scripts/ci_required.py"
    assert verify["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "CI_REQUIRED_NEEDS": "${{ toJSON(needs) }}",
        "CI_REQUIRED_MODE": "${{ needs.ci-mode.outputs.mode }}",
        "CI_REQUIRED_HEAD_SHA": "${{ github.event.pull_request.head.sha || github.sha }}",
    }
    # PyYAML's YAML 1.1 loader reads the Actions `on` key as True.
    triggers = workflow.get("on", workflow.get(True))
    assert triggers == {"pull_request": None, "workflow_dispatch": None}
