from __future__ import annotations

from pathlib import Path
import re
import shlex
import tomllib
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest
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


_INSTALL_COMMAND = re.compile(
    r"pip[\d.]*\s+install\b|\b(?:conda|mamba|micromamba)\s+install\b"
)
_PIP_INSTALL = re.compile(r"pip[\d.]*\s+install\b")
_HARMLESS_INSTALL_FLAGS = frozenset(
    {"--no-deps", "--require-hashes", "--no-cache-dir", "-q", "--quiet"}
)
_SCRIPT_SUFFIXES = frozenset({"", ".bash", ".py", ".sh"})


def _shell_commands(run_text: str) -> list[str]:
    """Split step text into simple commands, without continuations or comments."""

    joined = re.sub(r"\\\n\s*", " ", run_text)
    commands: list[str] = []
    for line in joined.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line)
        commands.extend(
            part.strip() for part in re.split(r"&&|\|\||;|\|", line) if part.strip()
        )
    return commands


def _install_is_acceptable(command: str) -> bool:
    if not _PIP_INSTALL.search(command):
        return False  # conda-family installs cannot take pip constraints
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    if "install" not in tokens:
        return False
    arguments = tokens[tokens.index("install") + 1 :]
    for index, argument in enumerate(arguments):
        if argument in {"-c", "--constraint"}:
            if arguments[index + 1 : index + 2] == [CI_CONSTRAINTS_NAME]:
                return True
        if argument == f"--constraint={CI_CONSTRAINTS_NAME}":
            return True
    # Unconstrained is acceptable only for an install that resolves nothing and
    # cannot name a version: the project, its built wheel, or a requirements
    # file, which is expected to pin (and hash) its own contents.
    if "--no-deps" not in arguments:
        return False
    targets = 0
    position = 0
    while position < len(arguments):
        argument = arguments[position]
        following = arguments[position + 1 : position + 2]
        if argument in _HARMLESS_INSTALL_FLAGS:
            position += 1
        elif argument in {"-e", "--editable"} and following == ["."]:
            targets += 1
            position += 2
        elif argument in {"-r", "--requirement"} and following:
            targets += 1
            position += 2
        elif argument == "dist/*.whl":
            targets += 1
            position += 1
        else:
            return False
    return targets > 0


def unconstrained_installs(run_text: str) -> list[str]:
    """Return the install commands in ``run_text`` that escape the CI pins."""

    return [
        command
        for command in _shell_commands(run_text)
        if _INSTALL_COMMAND.search(command) and not _install_is_acceptable(command)
    ]


def scripts_that_install(run_text: str, repository_root: Path) -> list[str]:
    """Return repository scripts named in ``run_text`` that install packages.

    One level only: a script that calls another script is not followed.
    """

    found: list[str] = []
    for token in re.findall(r"[\w./-]+", run_text):
        relative = token.removeprefix("./")
        path = repository_root / relative
        if relative in found or not path.is_file():
            continue
        script_like = (
            relative.startswith(("scripts/", ".github/"))
            or path.suffix in _SCRIPT_SUFFIXES
        )
        if not script_like or relative == CI_CONSTRAINTS_NAME:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if _INSTALL_COMMAND.search(text):
            found.append(relative)
    return found


def test_every_ci_install_that_resolves_dependencies_is_constrained() -> None:
    for job_name, job in _ci_jobs().items():
        commands = _run_commands(job)
        assert unconstrained_installs(commands) == [], (
            f"CI job {job_name!r} installs without {CI_CONSTRAINTS_NAME}."
        )
        assert scripts_that_install(commands, REPOSITORY_ROOT) == [], (
            f"CI job {job_name!r} runs a script that installs packages; "
            "install in ci.yml so the constraints are visible."
        )
        for step in job["steps"]:
            options = step.get("with") or {}
            if options.get("cache") == "pip":
                assert CI_CONSTRAINTS_NAME in options["cache-dependency-path"], (
                    f"CI job {job_name!r} caches pip without keying on "
                    f"{CI_CONSTRAINTS_NAME}."
                )


def test_the_install_check_sees_the_real_ci_installs() -> None:
    # Guards the parser: a check that finds no installs would pass vacuously.
    jobs = _ci_jobs()
    installs = {
        job_name: [
            command
            for command in _shell_commands(_run_commands(jobs[job_name]))
            if _INSTALL_COMMAND.search(command)
        ]
        for job_name in ("import-boundaries", "quality", "tests")
    }
    assert any("import-linter" in command for command in installs["import-boundaries"])
    for job_name in ("quality", "tests"):
        assert any(".[dev,gpu]" in command for command in installs[job_name])
        assert any("--upgrade pip" in command for command in installs[job_name])
    assert "python -m pip install --no-deps dist/*.whl" in installs["quality"]


@pytest.mark.parametrize(
    "run_text",
    [
        'python -m pip install -c ci-constraints.txt "import-linter>=2,<3"',
        "python -m pip install --no-deps -e .",
        "python -m pip install -c ci-constraints.txt --upgrade pip",
        'python -m pip install -c ci-constraints.txt -e ".[dev,gpu]" build',
        "python -m pip install --no-deps dist/*.whl",
        'python -m pip install --constraint ci-constraints.txt -e ".[dev,gpu]"',
        'python -m pip install --constraint=ci-constraints.txt -e ".[dev,gpu]"',
        "python -m pip install \\\n  -c ci-constraints.txt requests",
        # Megabouts, pull request #677.
        "python -m pip install --no-deps --require-hashes "
        "-r requirements-megabouts.txt",
        "python -m pip uninstall -y palette",
        "python -m build --wheel  # pip install happens in an isolated build env",
    ],
)
def test_constrained_and_dependency_free_installs_are_accepted(run_text: str) -> None:
    assert unconstrained_installs(run_text) == []


@pytest.mark.parametrize(
    "run_text",
    [
        "python -m pip install requests",
        "pip3 install requests",
        "pip3.11 install requests",
        "python -m pip \\\n  install requests",
        "python -m pip  install requests",
        "python -m pip install requests  # -c ci-constraints.txt",
        "python -m pip install --no-deps -e . && python -m pip install requests numpy",
        "python -m pip install --no-deps -e .; pip install requests",
        "python -m pip install --no-deps zarr==3.1.3",
        "python -m pip install --no-deps -e . zarr==3.1.3",
        "python -m pip install --no-deps",
        "python -m pip install -c other-constraints.txt requests",
        "python -m pip install -c",
        "uv pip install requests",
        "uv pip install --no-deps zarr==3.1.3",
        "conda install -y zarr",
        "mamba install -y zarr",
        "python -m pip install 'unbalanced",
    ],
)
def test_unconstrained_installs_are_rejected(run_text: str) -> None:
    assert unconstrained_installs(run_text) != []


def test_installs_hidden_in_a_repository_script_are_reported(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/ci_install.sh").write_text(
        "#!/usr/bin/env bash\npython -m pip install requests\n", encoding="utf-8"
    )
    (tmp_path / "scripts/ci_check.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "requirements-megabouts.txt").write_text(
        "# python -m pip install --no-deps --require-hashes -r this-file\n",
        encoding="utf-8",
    )

    assert unconstrained_installs("bash scripts/ci_install.sh") == []
    assert scripts_that_install("bash scripts/ci_install.sh", tmp_path) == [
        "scripts/ci_install.sh"
    ]
    assert scripts_that_install("./scripts/ci_install.sh", tmp_path) == [
        "scripts/ci_install.sh"
    ]
    assert scripts_that_install("python scripts/ci_check.py", tmp_path) == []
    assert (
        scripts_that_install(
            "python -m pip install --no-deps --require-hashes "
            "-r requirements-megabouts.txt",
            tmp_path,
        )
        == []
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
        # Deleting a pin would silently let that package float again.
        assert pin is not None, (
            f"{CI_CONSTRAINTS_NAME} has no pin for pyproject.toml's {text!r}."
        )
        version = next(iter(pin.specifier)).version
        assert requirement.specifier.contains(version, prereleases=True), (
            f"{CI_CONSTRAINTS_NAME} pins {pin}, outside pyproject.toml's {text!r}."
        )
