from __future__ import annotations

from pathlib import Path
import tomllib
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CI_WORKFLOW_PATH = REPOSITORY_ROOT / ".github" / "workflows" / "ci.yml"
CI_CONSTRAINTS_NAME = "ci-constraints.txt"


def _ci_jobs() -> dict[str, dict[str, Any]]:
    payload = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    jobs = payload.get("jobs")
    assert isinstance(jobs, dict), "CI workflow must declare a jobs mapping."
    return jobs


def _run_commands(job: dict[str, Any]) -> str:
    steps = job.get("steps")
    assert isinstance(steps, list), "Every quality gate job must declare steps."
    return "\n".join(
        str(step.get("run") or "") for step in steps if isinstance(step, dict)
    )


def _normalized_needs(job: dict[str, Any]) -> set[str]:
    needs = job.get("needs", ())
    if isinstance(needs, str):
        return {needs}
    assert isinstance(needs, (list, tuple)), "Job needs must be a string or sequence."
    return {str(value) for value in needs}


def test_ci_quality_gates_are_independent_jobs() -> None:
    jobs = _ci_jobs()
    gate_commands = {
        "import-boundaries": "lint-imports --config pyproject.toml",
        "file-size-ratchet": "python scripts/check_file_size_ratchet.py",
        "quality": "python -m pytest --collect-only -q tests/",
    }

    for job_name, command in gate_commands.items():
        assert job_name in jobs, f"Missing independent CI gate job: {job_name}."
        assert command in _run_commands(jobs[job_name])

    assert "python scripts/check_fps_authority_access.py" in _run_commands(
        jobs["import-boundaries"]
    )
    assert (
        "git diff --exit-code -- scripts/fps_authority_access_ratchet_baseline.json"
        in _run_commands(jobs["import-boundaries"])
    )
    assert "python scripts/check_keypoint_motion_authority_access.py" in _run_commands(
        jobs["import-boundaries"]
    )
    assert (
        "git diff --exit-code -- "
        "scripts/keypoint_motion_authority_access_ratchet_baseline.json"
        in _run_commands(jobs["import-boundaries"])
    )
    assert "python scripts/check_tail_payload_receipt_access.py" in _run_commands(
        jobs["import-boundaries"]
    )
    assert "python scripts/check_keypoint_review_vocabulary.py" in _run_commands(
        jobs["import-boundaries"]
    )
    assert (
        "git diff --exit-code -- "
        "scripts/keypoint_review_vocabulary_ratchet_baseline.json"
        in _run_commands(jobs["import-boundaries"])
    )

    for job_name in gate_commands:
        gate_dependencies = _normalized_needs(jobs[job_name]) & gate_commands.keys()
        assert not gate_dependencies, (
            f"CI gate {job_name!r} depends on other quality gates: "
            f"{sorted(gate_dependencies)}. A failed gate must not suppress another."
        )


def test_each_quality_gate_command_has_exactly_one_job_owner() -> None:
    jobs = _ci_jobs()
    commands = {
        "lint-imports --config pyproject.toml": "import-boundaries",
        "python scripts/check_fps_authority_access.py": "import-boundaries",
        "git diff --exit-code -- scripts/fps_authority_access_ratchet_baseline.json": (
            "import-boundaries"
        ),
        "python scripts/check_keypoint_motion_authority_access.py": (
            "import-boundaries"
        ),
        "git diff --exit-code -- "
        "scripts/keypoint_motion_authority_access_ratchet_baseline.json": (
            "import-boundaries"
        ),
        "python scripts/check_tail_payload_receipt_access.py": "import-boundaries",
        "python scripts/check_keypoint_review_vocabulary.py": "import-boundaries",
        "git diff --exit-code -- "
        "scripts/keypoint_review_vocabulary_ratchet_baseline.json": (
            "import-boundaries"
        ),
        "python scripts/check_file_size_ratchet.py": "file-size-ratchet",
        "python -m pytest --collect-only -q tests/": "quality",
    }

    for command, expected_owner in commands.items():
        owners = [
            job_name
            for job_name, job in jobs.items()
            if command in _run_commands(job)
        ]
        assert owners == [expected_owner]


def test_test_shards_publish_complete_file_timing_evidence() -> None:
    test_job = _ci_jobs()["tests"]
    assert test_job["strategy"]["matrix"]["shard"] == list(range(16))
    steps = test_job["steps"]
    by_name = {step.get("name"): step for step in steps}

    isolated = by_name["Run isolated subject-mask finalizer tests"]
    assert (
        isolated["if"]
        == "steps.subject-mask-finalizer-fixture-owner.outputs.selected == 'true'"
    )
    isolated_command = str(isolated["run"])
    assert (
        "python -m pytest tests/unit/fisheye/test_finalize_subject_masks.py"
        in isolated_command
    )
    assert "pytest-shard-${{ matrix.shard }}.subject-mask-finalizer.xml" in (
        isolated_command
    )

    run_command = str(by_name["Run non-GPU test shard"]["run"])
    assert "--shard-count 16" in run_command
    assert (
        "--deselect=tests/unit/fisheye/test_finalize_subject_masks.py"
        in run_command
    )
    assert "--junitxml=" in run_command
    assert "junit_family=legacy" in run_command
    assert "junit_duration_report=total" in run_command
    summary_command = str(by_name["Summarize per-file pytest durations"]["run"])
    assert "ci_pytest_junit_summary.py" in summary_command
    assert 'for report in ".ci-results/pytest-shard-${{ matrix.shard }}"*.xml' in (
        summary_command
    )
    assert 'junit_args+=(--junitxml "$report")' in summary_command
    upload = by_name["Upload pytest duration evidence"]
    assert upload["uses"] == "actions/upload-artifact@v4"
    assert upload["if"] == "always()"


def test_subject_shape_fixture_restores_for_all_shards_but_has_one_writer() -> None:
    steps = _ci_jobs()["tests"]["steps"]
    by_name = {step.get("name"): step for step in steps}

    assert "--shard-count 16" in str(
        by_name["Select canonical subject-shape fixture owner"]["run"]
    )
    assert "--shard-count 16" in str(
        by_name["Select canonical subject-mask finalizer fixture owner"]["run"]
    )
    restore = by_name["Restore canonical subject-shape source fixture"]
    assert restore["uses"] == "actions/cache/restore@v4"
    assert "if" not in restore
    save = by_name["Save canonical subject-shape source fixture"]
    assert save["uses"] == "actions/cache/save@v4"
    assert "subject-shape-fixture-owner.outputs.selected == 'true'" in save["if"]


def _ci_constraints() -> dict[str, Requirement]:
    pins: dict[str, Requirement] = {}
    text = (REPOSITORY_ROOT / CI_CONSTRAINTS_NAME).read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        requirement = Requirement(line)
        name = canonicalize_name(requirement.name)
        assert name not in pins, f"Duplicate CI constraint: {line}"
        pins[name] = requirement
    return pins


def test_every_ci_install_that_resolves_dependencies_is_constrained() -> None:
    # --no-deps installs resolve nothing: the project itself, its built wheel,
    # or a file that pins its own versions.
    for job_name, job in _ci_jobs().items():
        for line in _run_commands(job).splitlines():
            if "pip install" not in line or "--no-deps" in line:
                continue
            assert f"-c {CI_CONSTRAINTS_NAME}" in line, (
                f"CI job {job_name!r} installs without {CI_CONSTRAINTS_NAME}: "
                f"{line.strip()!r}"
            )

    for job_name, job in _ci_jobs().items():
        for step in job["steps"]:
            options = step.get("with") or {}
            if options.get("cache") == "pip":
                assert CI_CONSTRAINTS_NAME in options["cache-dependency-path"], (
                    f"CI job {job_name!r} caches pip without keying on "
                    f"{CI_CONSTRAINTS_NAME}."
                )


def test_ci_constraints_are_exact_pins_inside_the_declared_ranges() -> None:
    pins = _ci_constraints()
    assert "palette" not in pins
    for name, requirement in pins.items():
        specifiers = list(requirement.specifier)
        assert len(specifiers) == 1 and specifiers[0].operator == "==", name
        assert "*" not in specifiers[0].version, name
        assert not requirement.extras and not requirement.marker, name
        assert requirement.url is None, name

    project = tomllib.loads(
        (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]
    declared = [
        *project["dependencies"],
        *project["optional-dependencies"]["dev"],
        *project["optional-dependencies"]["gpu"],
    ]
    for text in declared:
        requirement = Requirement(text)
        pin = pins.get(canonicalize_name(requirement.name))
        if pin is None:
            continue
        version = next(iter(pin.specifier)).version
        assert requirement.specifier.contains(version, prereleases=True), (
            f"{CI_CONSTRAINTS_NAME} pins {pin}, outside pyproject.toml's {text!r}."
        )
