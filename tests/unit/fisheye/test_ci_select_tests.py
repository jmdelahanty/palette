from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts import ci_select_tests as select

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]

FILES = {
    "src/fisheye/__init__.py": "",
    "src/fisheye/shared/__init__.py": "from .geometry import area\n",
    "src/fisheye/shared/geometry.py": "def area():\n    return 1\n",
    "src/fisheye/shared/colors.py": "PALETTE = ()\n",
    "src/fisheye/analysis/__init__.py": "",
    "src/fisheye/analysis/bouts.py": "from fisheye.shared.geometry import area\n",
    "src/fisheye/analysis/report.py": "from fisheye.analysis import bouts\n",
    "src/fisheye/analysis/loader.py": (
        "import json\nNAME = 'bout_recipe_v1.json'\n"
    ),
    "src/fisheye/analysis/bout_recipe_v1.json": "{}\n",
    "scripts/make_report.py": "from fisheye.analysis import report\n",
    "scripts/orphan_tool.sh": "echo hi\n",
    "configs/rig.yaml": "a: 1\n",
    "configs/unused.yaml": "a: 1\n",
    "tests/conftest.py": 'pytest_plugins = ["tests.unit.plugin_fixtures"]\n',
    "tests/unit/plugin_fixtures.py": "",
    "tests/unit/helper_cases.py": "CASES = ()\n",
    "tests/fixtures/rig_v1/frame.npz": "x",
    "tests/fixtures/lonely/data.bin": "x",
    "tests/unit/test_geometry.py": "from fisheye.shared.geometry import area\n",
    "tests/unit/test_shared_reexport.py": "from fisheye.shared import area\n",
    "tests/unit/test_bouts.py": "import fisheye.analysis.bouts\n",
    "tests/unit/test_report.py": "from fisheye.analysis.report import bouts\n",
    "tests/unit/test_colors_by_name.py": (
        "import importlib\nM = importlib.import_module('fisheye.shared.' + 'colors')\n"
    ),
    "tests/unit/test_loader.py": "from fisheye.analysis import loader\n",
    "tests/unit/test_make_report.py": "from scripts import make_report\n",
    "tests/unit/test_rig.py": "PATH = 'configs/rig.yaml'\nFIX = 'rig_v1'\n",
    "tests/unit/test_cases.py": "from tests.unit.helper_cases import CASES\n",
    "tests/unit/test_readme.py": "TEXT = open('README.md').read()\n",
    "tests/unit/test_unrelated.py": "def test_x():\n    assert True\n",
    "tests/unit/test_tree_guard.py": (
        "from pathlib import Path\nROOT = Path(__file__).parents[2]\n"
        "FILES = sorted((ROOT / 'src').rglob('*.py'))\n"
    ),
    "tests/ci_guard_tests.txt": "# guards\ntests/unit/test_tree_guard.py\n",
    # A test file that other test files take fixtures from.
    "tests/unit/test_store_chain.py": "def chain():\n    return 1\n",
    "tests/unit/test_uses_chain.py": "from tests.unit.test_store_chain import chain\n",
    "tests/unit/test_uses_chain_relatively.py": "from . import test_store_chain\n",
    # A package outside src/ that tests import.
    "apps/__init__.py": "",
    "apps/viewer/__init__.py": "",
    "apps/viewer/widget.py": "W = 1\n",
    "apps/viewer/panel.py": "from apps.viewer import widget\n",
    "tests/unit/test_widget.py": "from apps.viewer.widget import W\n",
    "tests/unit/test_panel.py": "import apps.viewer.panel\n",
    "tests/unit/test_says_viewer.py": "WORD = 'viewer'\n",
    "tests/unit/test_runs_viewer.py": "CMD = ['python', '-m', 'apps.viewer']\n",
    # A scratch folder that tests put on sys.path.
    "playgrounds/heart_scripts/_common.py": "X = 1\n",
    "playgrounds/heart_scripts/measure.py": "from _common import X\n",
    "playgrounds/unused/idea.py": "Y = 1\n",
    "tests/unit/test_heart_folder.py": (
        "import sys\nsys.path.insert(0, 'playgrounds/heart_scripts')\n"
    ),
    "tests/unit/test_measure.py": "SCRIPT = 'measure.py'\n",
    # A data file loaded as stem + suffix.
    "workflows/chains/seed_chain_v1.json": "{}\n",
    "tests/unit/test_seed_chain.py": "NAME = 'seed_chain_v1'\n",
    # The stem as a word in source is too weak a link to follow.
    "src/fisheye/analysis/mentions.py": "NOTE = 'see seed_chain_v1'\n",
    "tests/unit/test_mentions.py": "from fisheye.analysis import mentions\n",
    "README.md": "readme\n",
    "tests/fixtures/rig_v1/README.md": "what the fixture is\n",
    "environment.yml": "name: env\n",
    "tests/unit/test_environment_file.py": "SPEC = 'environment.yml'\n",
    "docs/guide.md": "guide\n",
}


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for relative, text in FILES.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    # Keep the synthetic suite large enough that one test is not "most of it".
    for number in range(30):
        (tmp_path / f"tests/unit/test_filler_{number}.py").write_text(
            "def test_x():\n    assert True\n" * 40, encoding="utf-8"
        )
    # Names that many files contain say nothing about any one of them.
    for number in range(select.MAX_FILES_SHARING_A_NAME + 1):
        (tmp_path / f"tests/unit/test_generic_{number}.py").write_text(
            "DOC = 'fixtures README.md'\nWORD = 'environment unit'\n",
            encoding="utf-8",
        )
    return tmp_path


def _selected(repo: Path, *changed: str) -> set[str]:
    index = select.RepositoryIndex.build(repo)
    selection = select.select_tests(list(changed), index)
    assert selection.full_reasons == []
    return {Path(path).name for path in selection.tests}


def _decide(repo: Path, *changed: str, **overrides) -> select.Plan:
    arguments = {
        "event_name": "pull_request",
        "head_ref": "agent/palette/some-change",
        "labels": [],
        "changed_files": list(changed),
        "root": repo,
    }
    arguments.update(overrides)
    return select.decide(**arguments)


# ---------------------------------------------------------------- the mode


def test_ordinary_pull_request_is_fast(repo: Path) -> None:
    plan = _decide(repo, "src/fisheye/shared/colors.py")
    assert plan.mode == "fast"
    files = {path for part in plan.parts for path in part}
    assert "tests/unit/test_tree_guard.py" in files
    assert "tests/unit/test_colors_by_name.py" in files
    assert "tests/unit/test_unrelated.py" not in files
    assert (plan.selected, plan.guards) == (1, 1)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"head_ref": "agent/palette/batch-20270101-0930"}, "batch branch"),
        ({"labels": ["bug", "ci-full"]}, "label ci-full"),
        ({"event_name": "push"}, "event push"),
        ({"event_name": "workflow_dispatch"}, "event workflow_dispatch"),
        ({"event_name": ""}, "event unknown"),
        ({"labels": None}, "could not read the pull request's labels"),
        ({"changed_files": None}, "could not read the pull request's changed files"),
        ({"changed_files": ["docs/guide.md"] * 3000}, "3000 changed files"),
    ],
)
def test_runs_that_are_always_full(repo: Path, overrides: dict, reason: str) -> None:
    plan = _decide(repo, "docs/guide.md", **overrides)
    assert plan.mode == "full"
    assert plan.parts == []
    assert reason in plan.reasons[0]


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/ci.yml",
        ".github/workflows/main-integration.yml",
        ".github/anything-new.txt",
        "ci-constraints.txt",
        "pyproject.toml",
        "setup.py",
        "pytest.ini",
        "requirements-megabouts.txt",
        "tests/conftest.py",
        "tests/unit/fisheye/conftest.py",
        "tests/unit/plugin_fixtures.py",  # loaded through pytest_plugins
        "tests/registry_isolation.py",
        "tests/unit/__init__.py",
        "scripts/ci_select_tests.py",
        "scripts/ci_required.py",
        "scripts/ci_pytest_shard.py",
        "scripts/ci_pytest_duration_baseline.json",
        "scripts/py",
        "tests/ci_guard_tests.txt",
    ],
)
def test_ci_and_test_infrastructure_changes_are_full(repo: Path, path: str) -> None:
    plan = _decide(repo, "docs/guide.md", path)
    assert plan.mode == "full"
    assert plan.reasons == [f"CI or test infrastructure changed: {path}"]


@pytest.mark.parametrize(
    "path",
    [
        "brand_new_top_level_dir/thing.bin",
        "configs/unused.yaml",  # nothing names it
        "scripts/orphan_tool.sh",
        "tests/fixtures/lonely/data.bin",
        "src/fisheye/nowhere/blob.bin",
    ],
)
def test_a_change_that_cannot_be_related_to_tests_is_full(repo: Path, path: str) -> None:
    plan = _decide(repo, "src/fisheye/shared/colors.py", path)
    assert plan.mode == "full"
    assert any(path in reason for reason in plan.reasons)


def test_an_unparseable_python_file_is_full(repo: Path) -> None:
    (repo / "src/fisheye/shared/broken.py").write_text("def (:\n", encoding="utf-8")
    plan = _decide(repo, "src/fisheye/shared/colors.py")
    assert plan.mode == "full"
    assert "cannot parse src/fisheye/shared/broken.py" in plan.reasons[0]


def test_a_change_related_to_most_of_the_suite_is_full(repo: Path) -> None:
    plan = _decide(
        repo,
        *(f"tests/unit/test_filler_{n}.py" for n in range(30)),
        *(
            f"tests/unit/test_generic_{n}.py"
            for n in range(select.MAX_FILES_SHARING_A_NAME + 1)
        ),
    )
    assert plan.mode == "full"
    assert "% of the suite" in plan.reasons[0]


def test_missing_or_empty_guard_list_is_full(repo: Path) -> None:
    (repo / "tests/ci_guard_tests.txt").write_text("# none\n", encoding="utf-8")
    assert _decide(repo, "docs/guide.md").mode == "full"
    (repo / "tests/ci_guard_tests.txt").unlink()
    assert _decide(repo, "docs/guide.md").mode == "full"


@pytest.mark.parametrize(
    "changed",
    [
        ["docs/guide.md"],
        ["docs/design/2027-01-01-x/plan.md", ".claude/skills/palette-x/SKILL.md"],
        ["AGENTS.md", "src/fisheye/analysis/NOTES.md"],
        ["playgrounds/scratch.py", "meeting_artifacts/a.pptx"],
    ],
)
def test_docs_and_skills_changes_run_only_the_guards(repo: Path, changed) -> None:
    plan = _decide(repo, *changed)
    assert plan.mode == "fast"
    assert plan.selected == 0
    assert plan.parts == [["tests/unit/test_tree_guard.py"]]


def test_a_changed_document_selects_the_tests_that_name_it(repo: Path) -> None:
    assert _selected(repo, "docs/guide.md") == set()
    (repo / "tests/unit/test_guide.py").write_text("DOC = 'guide.md'\n")
    assert _selected(repo, "docs/guide.md") == {"test_guide.py"}
    # The root README's path is its name, so every test naming it is related.
    named = _selected(repo, "README.md")
    assert "test_readme.py" in named
    assert len(named) == select.MAX_FILES_SHARING_A_NAME + 2


def test_generic_bare_names_are_not_search_words(repo: Path) -> None:
    # "README.md" is in too many files to mean this README: the fixture
    # folder's name relates it to its tests instead.
    assert _selected(repo, "tests/fixtures/rig_v1/README.md") == {"test_rig.py"}
    assert _decide(repo, "tests/fixtures/rig_v1/README.md").mode == "fast"
    # "environment.yml" is specific; the word "environment" is not.
    assert _selected(repo, "environment.yml") == {"test_environment_file.py"}
    assert _decide(repo, "environment.yml").mode == "fast"
    # A README nothing else points at, outside tests/: only its path counts.
    assert _selected(repo, "docs/design/x/README.md") == set()

    index = select.RepositoryIndex.build(repo)
    # The generic files and the one that names environment.yml.
    generic = select.MAX_FILES_SHARING_A_NAME + 2
    assert len(index.paths_naming(["environment"])) == generic
    assert index.paths_naming_specifically(["environment"]) == set()
    assert len(index.paths_naming_specifically(["environment"], always=["environment"])) == generic
    assert index.paths_naming_specifically(["rig_v1"]) == {"tests/unit/test_rig.py"}
    assert index.paths_naming_specifically(["rig_v1"], within=set()) == set()


# ---------------------------------------------------------- the selection


def test_changed_test_file_selects_itself_and_a_deleted_one_nothing(repo) -> None:
    assert _selected(repo, "tests/unit/test_unrelated.py") == {"test_unrelated.py"}
    assert _selected(repo, "tests/unit/test_deleted_in_this_change.py") == set()


def test_changed_module_selects_importers_reexports_and_names(repo: Path) -> None:
    assert _selected(repo, "src/fisheye/shared/geometry.py") == {
        "test_geometry.py",  # imports it
        "test_shared_reexport.py",  # imports the package that re-exports it
        "test_bouts.py",  # imports a module that imports it
    }
    # One level of importers is followed: report.py imports bouts, so
    # test_report is selected; scripts/make_report.py imports report, so
    # test_make_report is two levels away and is left to the full run.
    assert _selected(repo, "src/fisheye/analysis/bouts.py") == {
        "test_bouts.py",
        "test_report.py",
    }
    # Named only in a string: found by the module's stem.
    assert _selected(repo, "src/fisheye/shared/colors.py") == {
        "test_colors_by_name.py"
    }


def test_deleted_module_still_selects_the_tests_that_import_it(repo: Path) -> None:
    (repo / "src/fisheye/shared/geometry.py").unlink()
    assert {"test_geometry.py", "test_bouts.py"} <= _selected(
        repo, "src/fisheye/shared/geometry.py"
    )


def test_package_init_selects_everything_below_the_package(repo: Path) -> None:
    assert _selected(repo, "src/fisheye/analysis/__init__.py") >= {
        "test_bouts.py",
        "test_report.py",
        "test_loader.py",
    }


def test_package_data_selects_through_the_module_that_names_it(repo: Path) -> None:
    assert _selected(repo, "src/fisheye/analysis/bout_recipe_v1.json") == {
        "test_loader.py"
    }


def test_script_helper_fixture_and_config_changes(repo: Path) -> None:
    assert _selected(repo, "scripts/make_report.py") == {"test_make_report.py"}
    assert _selected(repo, "tests/unit/helper_cases.py") == {"test_cases.py"}
    assert _selected(repo, "tests/fixtures/rig_v1/frame.npz") == {"test_rig.py"}
    assert _selected(repo, "configs/rig.yaml") == {"test_rig.py"}


def test_changed_test_file_selects_the_test_files_that_import_from_it(repo) -> None:
    assert _selected(repo, "tests/unit/test_store_chain.py") == {
        "test_store_chain.py",
        "test_uses_chain.py",
        "test_uses_chain_relatively.py",
    }


def test_package_init_outside_src_selects_tests_of_the_package(repo: Path) -> None:
    # Importing apps.viewer.widget runs apps/viewer/__init__.py. The package's
    # directory name is not matched as a word: test_says_viewer stays out.
    assert _selected(repo, "apps/viewer/__init__.py") == {
        "test_widget.py",
        "test_panel.py",
        "test_runs_viewer.py",  # names the package by its dotted path
    }
    assert _selected(repo, "apps/viewer/widget.py") == {
        "test_widget.py",
        "test_panel.py",
    }


def test_scratch_roots_are_related_to_tests_by_reference_not_assumed_inert(
    repo: Path,
) -> None:
    assert _selected(repo, "playgrounds/heart_scripts/_common.py") == {
        "test_heart_folder.py",  # puts the folder on sys.path
        "test_measure.py",  # loads by file name a script that imports it
    }
    # Nothing refers to it: no test, and no full run either.
    assert _selected(repo, "playgrounds/unused/idea.py") == set()
    assert _decide(repo, "playgrounds/unused/idea.py").mode == "fast"


def test_data_file_is_found_by_its_bare_stem_in_tests(repo: Path) -> None:
    assert _selected(repo, "workflows/chains/seed_chain_v1.json") == {
        "test_seed_chain.py"
    }


def test_rename_selects_by_the_old_name_too(repo: Path) -> None:
    # The module was renamed: tests still importing the old name must run.
    (repo / "src/fisheye/shared/geometry.py").rename(
        repo / "src/fisheye/shared/shapes.py"
    )
    assert _selected(repo, "src/fisheye/shared/shapes.py") == set()
    assert "test_geometry.py" in _selected(
        repo, "src/fisheye/shared/shapes.py", "src/fisheye/shared/geometry.py"
    )


def test_github_reads_ask_for_labels_and_for_both_names_of_a_rename(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return select.subprocess.CompletedProcess(command, 0, "one\n\ntwo\n", "")

    monkeypatch.setattr(select.subprocess, "run", fake_run)

    assert select.pull_request_labels("o/r", "7") == ["one", "two"]
    assert calls[-1][-3:] == ["repos/o/r/pulls/7", "--jq", ".labels[].name"]
    assert select.pull_request_changed_files("o/r", "7") == ["one", "two"]
    assert calls[-1][-4:] == [
        "--paginate",
        "repos/o/r/pulls/7/files?per_page=100",
        "--jq",
        ".[] | .filename, (.previous_filename // empty)",
    ]

    def failing_run(command, **kwargs):
        raise select.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(select.subprocess, "run", failing_run)
    assert select.pull_request_labels("o/r", "7") is None
    assert select.pull_request_changed_files("o/r", "7") is None


def test_a_plan_that_runs_out_of_time_is_full(repo: Path) -> None:
    plan = _decide(repo, "src/fisheye/shared/colors.py", budget_seconds=-1.0)
    assert plan.mode == "full"
    assert plan.reasons == ["the selection ran out of time"]
    assert _decide(repo, "src/fisheye/shared/colors.py").mode == "fast"


def test_a_plan_too_large_to_pass_on_is_full(repo: Path, monkeypatch) -> None:
    assert _decide(repo, "src/fisheye/shared/colors.py").mode == "fast"
    monkeypatch.setattr(select, "MAX_PLAN_BYTES", 40)
    plan = _decide(repo, "src/fisheye/shared/colors.py")
    assert plan.mode == "full"
    assert "too large to pass on" in plan.reasons[0]


def test_naming_lookup_matches_whole_words_and_multi_token_names(repo: Path) -> None:
    index = select.RepositoryIndex.build(repo)
    assert index.paths_naming(["rig_v1"]) == {"tests/unit/test_rig.py"}
    assert index.paths_naming(["rig_v"]) == set()
    assert index.paths_naming(["configs/rig.yaml"]) == {"tests/unit/test_rig.py"}
    assert index.paths_naming(["rig.yaml"]) == {"tests/unit/test_rig.py"}
    assert index.paths_naming(["ig.yaml", "", "..."]) == set()


def test_classification_of_representative_paths() -> None:
    expected = {
        "src/fisheye/analysis/bouts.py": "source",
        "src/fisheye/labeling/templates/a.html.j2": "source_data",
        "tests/unit/fisheye/test_x.py": "test",
        "tests/unit/fisheye/x_fixtures.py": "test_support",
        "tests/fixtures/a/b.npz": "test_support",
        "tests/fixtures/a/README.md": "test_support",
        "scripts/check_x.py": "script",
        "scripts/run.sh": "referenced",
        "workflows/chain.smk": "referenced",
        "environment.yml": "referenced",
        "docs/diagnostics/zarr_array_schema_census.json": "documentation",
        ".claude/skills/a/SKILL.md": "documentation",
        "playgrounds/a.py": "optional",
        "somewhere/new.py": "unknown",
        "tests/unit/fisheye/conftest.py": "infrastructure",
        "scripts/ci_new_tool.py": "infrastructure",
    }
    for path, category in expected.items():
        assert select.classify_changed_file(path) == category, path


# ------------------------------------------------------------ the fast run


def test_parts_are_balanced_and_complete() -> None:
    seconds = {f"tests/test_{n}.py": float(duration) for n, duration in enumerate(
        (900, 300, 300, 200, 100, 50, 50, 10, 1, 1)
    )}
    parts = select.split_into_parts(list(seconds), seconds)
    assert sorted(path for part in parts for path in part) == sorted(seconds)
    assert len(parts) == 5  # ceil(1912 / 420)
    assert parts[0] == ["tests/test_0.py"]
    many = {f"tests/test_{n}.py": 400.0 for n in range(40)}
    assert len(select.split_into_parts(list(many), many)) == select.MAX_FAST_PARTS
    # The second GitHub probe: 226 files, about 148 test-minutes. With as many
    # parts as the full run has shards, none runs far beyond the target.
    assert select.MAX_FAST_PARTS == 16
    probe = {f"tests/test_{n}.py": 148 * 60 / 226 for n in range(226)}
    parts = select.split_into_parts(list(probe), probe)
    assert len(parts) == 16
    assert max(sum(probe[path] for path in part) for part in parts) < 600
    assert select.split_into_parts(["tests/a.py"], {"tests/a.py": 0.1}) == [
        ["tests/a.py"]
    ]


def test_run_part_isolates_the_finalizer_file_and_reports_failure() -> None:
    isolated = select.ISOLATED_TEST_FILES[0]
    plan = {"mode": "fast", "parts": [["tests/a.py", isolated, "tests/b.py"]]}
    calls: list[list[str]] = []

    def run(command, cwd):
        calls.append([item for item in command if item.startswith("tests/")])
        assert command[1:6] == ["-m", "pytest", "-q", "-m", "not gpu"]
        return 0

    assert select.run_part(plan, 0, run=run) == 0
    assert calls == [[isolated], ["tests/a.py", "tests/b.py"]]

    codes = iter([0, 1])
    assert select.run_part(plan, 0, run=lambda command, cwd: next(codes)) == 1
    codes = iter([1, 0])
    assert select.run_part(plan, 0, run=lambda command, cwd: next(codes)) == 1
    # Exit code 5: every collected test was deselected.
    assert select.run_part(plan, 0, run=lambda command, cwd: 5) == 0


@pytest.mark.parametrize(
    ("plan", "index"),
    [
        ({"mode": "full", "parts": [["tests/a.py"]]}, 0),
        ({"mode": "fast", "parts": [["tests/a.py"]]}, 1),
        ({"mode": "fast", "parts": [["tests/a.py"]]}, -1),
        ({"mode": "fast", "parts": [[]]}, 0),
        ({"mode": "fast"}, 0),
        ({}, 0),
    ],
)
def test_run_part_refuses_a_plan_it_cannot_run(plan: dict, index: int) -> None:
    def run(command, cwd):
        raise AssertionError("nothing may run")

    assert select.run_part(plan, index, run=run) == 1


def test_fast_gate_is_green_only_for_a_fast_run_whose_jobs_all_succeeded() -> None:
    needs = {name: {"result": "success"} for name in ("ci-mode", "quality", "fast-tests")}
    code, message = select.fast_gate("fast", needs)
    assert code == 0
    assert "this is not merge evidence" in message
    for result in ("failure", "skipped", "cancelled", None):
        broken = {**needs, "fast-tests": {"result": result}}
        assert select.fast_gate("fast", broken) == (
            1,
            "ci-fast: FAIL: not successful: fast-tests",
        )
    for mode in ("full", "", "FAST"):
        assert select.fast_gate(mode, needs)[0] == 1
    for missing in (None, {}, [], "success"):
        assert select.fast_gate("fast", missing)[0] == 1


def test_plan_command_writes_single_line_outputs(repo: Path, tmp_path, monkeypatch, capsys):
    changed = tmp_path / "changed.txt"
    changed.write_text("src/fisheye/shared/colors.py\n", encoding="utf-8")
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    arguments = [
        "--repo-root", str(repo), "plan", "--event", "pull_request",
        "--head-ref", "feature", "--changed-files-from", str(changed),
    ]

    assert select.main(arguments) == 0
    lines = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert set(lines) == {"mode", "reason", "parts", "plan"}
    assert lines["mode"] == "fast"
    assert json.loads(lines["parts"]) == [0]
    plan = json.loads(lines["plan"])
    assert plan["mode"] == "fast"
    assert "tests/unit/test_colors_by_name.py" in plan["parts"][0]
    assert "CI mode: fast" in capsys.readouterr().out

    output.write_text("")
    assert select.main([*arguments, "--label", "ci-full"]) == 0
    lines = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert lines["mode"] == "full"
    # A full run still publishes a valid matrix for the skipped fast job.
    assert json.loads(lines["parts"]) == [0]
    assert json.loads(lines["plan"])["parts"] == []


def test_github_context_failures_resolve_to_full(repo: Path, tmp_path, monkeypatch, capsys):
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 7}}), encoding="utf-8")
    for name, value in {
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_HEAD_REF": "feature",
        "GITHUB_REPOSITORY": "jmdelahanty/palette",
        "GITHUB_EVENT_PATH": str(event),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    answers = {"labels": [], "files": ["docs/guide.md"]}
    monkeypatch.setattr(select, "pull_request_labels", lambda *_: answers["labels"])
    monkeypatch.setattr(
        select, "pull_request_changed_files", lambda *_: answers["files"]
    )
    arguments = ["--repo-root", str(repo), "plan", "--json"]

    def mode() -> str:
        assert select.main(arguments) == 0
        return json.loads(capsys.readouterr().out.splitlines()[-1])["mode"]

    assert mode() == "fast"
    answers["labels"] = ["ci-full"]
    assert mode() == "full"
    answers["labels"] = None  # the API call failed
    assert mode() == "full"
    answers.update(labels=[], files=None)
    assert mode() == "full"
    answers["files"] = []  # a pull request always changes something
    assert mode() == "full"
    answers["files"] = ["docs/guide.md"]
    event.write_text("{}", encoding="utf-8")  # no pull request number
    assert mode() == "full"
    monkeypatch.setenv("GITHUB_HEAD_REF", "agent/palette/batch-20270101-0930")
    assert mode() == "full"


# ------------------------------------------------- the real repository


def test_guard_list_owns_every_source_scanning_test_file() -> None:
    listed = select.read_guard_manifest(REPOSITORY_ROOT)
    assert listed == sorted(set(listed)), "keep the guard list sorted and unique"
    absent = [path for path in listed if not (REPOSITORY_ROOT / path).is_file()]
    assert absent == [], f"{select.GUARD_MANIFEST} lists files that do not exist"
    missing = sorted(set(select.detected_guards(REPOSITORY_ROOT)) - set(listed))
    assert missing == [], (
        "These test files walk or parse the repository, so every fast CI run "
        f"must include them. Add them to {select.GUARD_MANIFEST}: {missing}"
    )
    assert "tests/unit/fisheye/test_ci_select_tests.py" in listed
    assert "tests/unit/fisheye/test_ci_required.py" in listed


def test_guard_detection_examples() -> None:
    walker = "ROOT = Path(__file__).parents[3]\nfor p in (ROOT / 'src').rglob('*.py'): pass\n"
    assert select.looks_like_source_scanning_guard("tests/unit/test_a.py", walker)
    assert select.looks_like_source_scanning_guard("tests/unit/test_check_x.py", "")
    assert select.looks_like_source_scanning_guard("tests/unit/test_ci_x.py", "")
    assert not select.looks_like_source_scanning_guard(
        "tests/unit/test_a.py", "files = sorted(tmp_path.glob('*.json'))\n"
    )
    assert not select.looks_like_source_scanning_guard(
        "tests/unit/test_a.py", "ROOT = Path(__file__).parents[3]\n"
    )


def test_real_repository_decisions() -> None:
    index = select.RepositoryIndex.build(REPOSITORY_ROOT)
    assert index.unparsed == []

    def decide(*changed: str) -> select.Plan:
        return select.decide(
            event_name="pull_request",
            head_ref="agent/palette/example",
            labels=[],
            changed_files=list(changed),
            root=REPOSITORY_ROOT,
            index=index,
        )

    docs = decide("docs/ci_modes.md", "AGENTS.md")
    assert docs.mode == "fast"
    assert docs.guards == len(select.read_guard_manifest(REPOSITORY_ROOT))

    source = decide("src/fisheye/shared/pose_schema.py")
    assert source.mode == "fast"
    assert source.selected > 0
    files = [path for part in source.parts for path in part]
    assert len(files) == len(set(files))
    assert set(select.read_guard_manifest(REPOSITORY_ROOT)) <= set(files)
    assert 1 <= len(source.parts) <= select.MAX_FAST_PARTS

    for readme, folder in (
        ("tests/fixtures/orange_dish_rim_v4/README.md", "orange_dish_rim_v4"),
        ("tests/fixtures/recording_transfer_v3_2/README.md", "recording_transfer_v3_2"),
    ):
        plan = decide(readme)
        assert plan.mode == "fast", plan.reasons
        folder_tests = index.paths_naming([folder]) & set(index.test_files)
        assert folder_tests
        assert folder_tests <= {path for part in plan.parts for path in part}
        assert plan.selected <= 2 * len(folder_tests) + 5
    environment = decide("environment.yml")
    assert environment.mode == "fast", environment.reasons
    assert 0 < environment.selected <= select.MAX_FILES_SHARING_A_NAME

    assert decide(".github/workflows/ci.yml").mode == "full"
    assert decide("tests/conftest.py").mode == "full"
    assert decide("tests/unit/fisheye/chaser_test_fixtures.py").mode == "full"
    assert decide("a_new_top_level_directory/file.bin").mode == "full"


# ------------------------------------------------------ the workflow wiring


def _ci_jobs() -> dict:
    text = (REPOSITORY_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["jobs"]


def test_mode_job_publishes_exactly_what_the_plan_step_writes(
    repo: Path, tmp_path, monkeypatch
) -> None:
    job = _ci_jobs()["ci-mode"]
    step = job["steps"][-1]
    assert step["id"] == "plan"
    assert step["run"] == "python scripts/ci_select_tests.py plan"
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}"}
    assert job["outputs"] == {
        "mode": "${{ steps.plan.outputs.mode }}",
        "parts": "${{ steps.plan.outputs.parts }}",
        "plan": "${{ steps.plan.outputs.plan }}",
    }
    assert job["permissions"] == {"contents": "read", "pull-requests": "read"}

    # ... and the command really writes every one of those names.
    changed = tmp_path / "changed.txt"
    changed.write_text("docs/guide.md\n", encoding="utf-8")
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    select.main(
        [
            "--repo-root", str(repo), "plan", "--event", "pull_request",
            "--head-ref", "feature", "--changed-files-from", str(changed),
        ]
    )
    written = {line.split("=", 1)[0] for line in output.read_text().splitlines()}
    assert set(job["outputs"]) <= written


def test_fast_jobs_run_the_plan_and_the_gate() -> None:
    jobs = _ci_jobs()
    fast = jobs["fast-tests"]
    assert fast["strategy"] == {
        "fail-fast": False,
        "matrix": {"part": "${{ fromJSON(needs.ci-mode.outputs.parts || '[0]') }}"},
    }
    run = fast["steps"][-1]
    assert run == {
        "name": "Run guard tests and the tests related to the change",
        "env": {"CI_FAST_PLAN": "${{ needs.ci-mode.outputs.plan }}"},
        "run": 'python scripts/ci_select_tests.py run-part --index "${{ matrix.part }}"',
    }
    assert all("if" not in step for step in fast["steps"])

    gate = jobs["ci-fast"]["steps"][-1]
    assert gate == {
        "name": "Require a passing fast run",
        "env": {
            "CI_MODE": "${{ needs.ci-mode.outputs.mode }}",
            "CI_FAST_NEEDS": "${{ toJSON(needs) }}",
        },
        "run": "python scripts/ci_select_tests.py gate",
    }


def test_run_part_and_gate_commands_read_those_environment_names(monkeypatch) -> None:
    ran: list[list[str]] = []
    plan = {"mode": "fast", "parts": [["tests/a.py"], ["tests/b.py"]]}
    monkeypatch.setenv("CI_FAST_PLAN", json.dumps(plan))
    monkeypatch.setattr(
        select,
        "run_part",
        lambda plan, index: ran.append([plan["parts"][index][0]]) or 0,
    )
    assert select.main(["run-part", "--index", "1"]) == 0
    assert ran == [["tests/b.py"]]
    monkeypatch.delenv("CI_FAST_PLAN")
    assert select.main(["run-part", "--index", "0"]) == 1

    monkeypatch.setenv("CI_MODE", "fast")
    monkeypatch.setenv("CI_FAST_NEEDS", json.dumps({"fast-tests": {"result": "success"}}))
    assert select.main(["gate"]) == 0
    monkeypatch.setenv("CI_FAST_NEEDS", json.dumps({"fast-tests": {"result": "failure"}}))
    assert select.main(["gate"]) == 1
    monkeypatch.setenv("CI_FAST_NEEDS", "not json")
    assert select.main(["gate"]) == 1
