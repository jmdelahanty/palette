#!/usr/bin/env python3
"""Decide a CI run's mode and choose the tests a fast run executes.

CI has two modes (see docs/ci_modes.md):

- ``full``: every job of ``.github/workflows/ci.yml``, all 16 test shards.
  Only a full green run on the exact merge candidate is merge evidence.
- ``fast``: the static checks, the source-scanning guard tests listed in
  ``tests/ci_guard_tests.txt`` and the tests this script relates to the
  changed files. The shards are skipped and ``ci-required`` fails on purpose.

A run is full unless it is a pull request that is not a merge-queue batch,
does not carry the ``ci-full`` label, changes no CI or test infrastructure,
and changes only files this script can relate to tests. Every doubt resolves
to full: an unreadable event, an unknown path, a file nothing refers to.

Standard library only, so the mode job needs no install.

    scripts/py scripts/ci_select_tests.py plan --event pull_request \\
        --head-ref my-branch --changed-files-from changed.txt
    scripts/py scripts/ci_select_tests.py guards --write
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time
from typing import Iterable, Mapping, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

MODE_FULL = "full"
MODE_FAST = "fast"
BATCH_BRANCH_PREFIX = "agent/palette/batch-"
FULL_RUN_LABEL = "ci-full"
GUARD_MANIFEST = "tests/ci_guard_tests.txt"
DURATION_BASELINE = "scripts/ci_pytest_duration_baseline.json"
FAST_NOT_MERGE_EVIDENCE = (
    "fast run: this is not merge evidence; merge goes through a batch branch "
    f"or the {FULL_RUN_LABEL} label"
)

# The full shards run this file in a pytest process of its own; so does a
# fast part.
ISOLATED_TEST_FILES = ("tests/unit/fisheye/test_finalize_subject_masks.py",)

TARGET_PART_SECONDS = 420.0
# As many runners as the full run's shards. With a cap of 8, a change to a
# widely imported module ran parts of 16 to 25 minutes against this target.
MAX_FAST_PARTS = 16
# A bare file name, stem or folder name is a search word only while at most
# this many test files contain it. "README.md", "environment" or "fisheye"
# say nothing about which tests a file belongs to; such a file is related to
# tests by its full path and by whatever more specific name remains.
MAX_FILES_SHARING_A_NAME = 20
# A fast run this large saves nothing over the full run and proves less.
FULL_ABOVE_FRACTION_OF_SUITE = 0.5
# The plan travels to each part as one environment variable.
MAX_PLAN_BYTES = 100_000
# The pull-request files API stops at 3,000 entries.
MAX_CHANGED_FILES = 2_500
# The mode job has a 10-minute timeout; a plan that is still being worked out
# after this long becomes a full run instead of a timed-out job.
PLAN_BUDGET_SECONDS = 240.0

INFRASTRUCTURE_FILES = frozenset(
    {
        ".importlinter",
        "ci-constraints.txt",
        "pyproject.toml",
        "pytest.ini",
        "requirements-megabouts.txt",
        "scripts/py",
        "setup.cfg",
        "setup.py",
        "tox.ini",
        DURATION_BASELINE,
        GUARD_MANIFEST,
    }
)
DOCUMENTATION_ROOTS = ("docs/", ".claude/")
DOCUMENTATION_FILES = frozenset({".gitignore", ".gitattributes", "LICENSE"})
# Changed files here are related to tests by name; with no referrer at all
# the change is unclassifiable and the run is full.
REFERENCED_ROOTS = (
    "apps/",
    "configs/",
    "containers/",
    "diagnostics/",
    "examples/",
    "experimental_training/",
    "tools/",
    "workflows/",
)
# A change here that no indexed file refers to needs no test; one that is
# referred to is related to tests like any other file. Nothing is assumed.
UNREFERENCED_OK_ROOTS = (
    "agents_todo/",
    "matlab/",
    "meeting_artifacts/",
    "playgrounds/",
)
# Python outside src/, scripts/ and tests/ that tests import or load by path.
OTHER_PYTHON_ROOTS = (
    "apps",
    "diagnostics",
    "experimental_training",
    "playgrounds",
    "tools",
    "workflows",
)

# A test file is a source-scanning guard when it walks or parses files and
# also locates the repository, or when its name marks it as a CI or check
# test. Such a test can break on a change to any file, so every fast run
# includes it. tests/ci_guard_tests.txt is the owning list; this pattern only
# keeps that list from missing a new one.
_GUARD_WALK = re.compile(
    r"rglob\(|os\.walk\(|\.glob\(|ast\.parse\(|ast\.walk\(|inspect\.getsource"
    r"|walk_packages\(|iter_modules\(|ls-files"
)
_GUARD_ROOT = re.compile(
    r"""["']src["']|src/fisheye|parents\[\d\]|repo_root|REPO_ROOT"""
    r"""|REPOSITORY_ROOT|\bROOT\b|\bREPO\b|fisheye\.__file__"""
)
_GUARD_NAME = re.compile(
    r"^test_(check_|ci_|main_integration|pytest_host|registry_isolation"
    r"|pre_push|zarr_storage_census|package_data)"
)


# --------------------------------------------------------------------------
# Classification


def _is_test_file(path: str) -> bool:
    name = PurePosixPath(path).name
    return (
        path.startswith("tests/") and name.startswith("test_") and name.endswith(".py")
    )


def classify_changed_file(path: str, *, plugin_modules: frozenset[str] = frozenset()):
    """Return the category that decides how ``path`` relates to tests."""

    pure = PurePosixPath(path)
    if (
        path in INFRASTRUCTURE_FILES
        or path.startswith(".github/")
        or path.startswith("scripts/ci_")
        or pure.name == "conftest.py"
        or path in plugin_modules
    ):
        return "infrastructure"
    if path.startswith("tests/"):
        if _is_test_file(path):
            return "test"
        if pure.suffix == ".py" and (len(pure.parts) == 2 or pure.name == "__init__.py"):
            # tests/*.py are imported by conftest; __init__ makes a package.
            return "infrastructure"
        return "test_support"
    if (
        path.startswith(DOCUMENTATION_ROOTS)
        or pure.suffix == ".md"
        or path in DOCUMENTATION_FILES
    ):
        return "documentation"
    if path.startswith(UNREFERENCED_OK_ROOTS):
        return "optional"
    if path.startswith("src/"):
        return "source" if pure.suffix == ".py" else "source_data"
    if path.startswith("scripts/"):
        return "script" if pure.suffix == ".py" else "referenced"
    if path.startswith(REFERENCED_ROOTS) or len(pure.parts) == 1:
        return "referenced"
    return "unknown"


# --------------------------------------------------------------------------
# Repository index


def _module_name(path: str) -> str | None:
    """Return the dotted name a Python file is imported by, if any."""

    pure = PurePosixPath(path)
    if pure.suffix != ".py":
        return None
    parts = list(pure.with_suffix("").parts)
    if parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def _imported_names(tree: ast.AST, module: str | None, is_package: bool) -> set[str]:
    """Return every absolute dotted name the parsed file imports.

    ``from a.b import c`` yields ``a.b`` and ``a.b.c``; every name also yields
    its parent packages, because importing ``a.b.c`` runs ``a`` and ``a.b``.
    """

    names: set[str] = set()
    package = (module or "").split(".") if module else []
    if package and not is_package:
        package = package[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)] if package else []
                if node.level - 1 > len(package):
                    continue
                stem = ".".join([*base, *(node.module.split(".") if node.module else [])])
            else:
                stem = node.module or ""
            if not stem:
                continue
            names.add(stem)
            names.update(f"{stem}.{alias.name}" for alias in node.names)
    expanded: set[str] = set()
    for name in names:
        parts = name.split(".")
        expanded.update(".".join(parts[:count]) for count in range(1, len(parts) + 1))
    return expanded


def _word(text: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(text)}(?![A-Za-z0-9_])")


_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def _import_aliases(path: str) -> set[str]:
    """Return the dotted names by which ``path`` can be imported."""

    module = _module_name(path)
    if not module:
        return set()
    names = {module}
    if not path.startswith(("src/", "tests/")):
        # Scripts, apps and playground files are also imported by bare name
        # from their own directory.
        names.add(module.split(".")[-1])
        names.add(module.split(".", 1)[-1])
    return names


@dataclass
class RepositoryIndex:
    """Text and imports of every Python file that can relate a change to a test."""

    root: Path
    texts: dict[str, str] = field(default_factory=dict)
    imports: dict[str, set[str]] = field(default_factory=dict)
    unparsed: list[str] = field(default_factory=list)
    _by_token: dict[str, set[str]] | None = None
    _by_import: dict[str, set[str]] | None = None

    @classmethod
    def build(cls, root: Path) -> "RepositoryIndex":
        index = cls(root=root)
        files: list[Path] = sorted(root.glob("*.py"))
        for top in ("src", "scripts", "tests", *OTHER_PYTHON_ROOTS):
            files.extend(sorted((root / top).rglob("*.py")))
        for path in files:
            relative = path.relative_to(root).as_posix()
            try:
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text)
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                if relative.startswith(("src/", "scripts/", "tests/")):
                    index.unparsed.append(relative)
                continue
            index.texts[relative] = text
            index.imports[relative] = _imported_names(
                tree, _module_name(relative), path.name == "__init__.py"
            )
        return index

    @property
    def test_files(self) -> list[str]:
        return [path for path in self.texts if _is_test_file(path)]

    def paths_naming(self, needles: Iterable[str]) -> set[str]:
        """Return the indexed files whose text contains a needle as a word.

        One pass over every text builds a token index; each needle is then a
        set lookup, confirmed by a pattern only when it is not one token.
        """

        if self._by_token is None:
            self._by_token = {}
            for path, text in self.texts.items():
                for token in set(_TOKEN.findall(text)):
                    self._by_token.setdefault(token, set()).add(path)
        found: set[str] = set()
        for needle in needles:
            tokens = _TOKEN.findall(needle or "")
            if not tokens:
                continue
            candidates = set.intersection(
                *(self._by_token.get(token, set()) for token in tokens)
            )
            if tokens == [needle]:
                found |= candidates
            elif candidates:
                pattern = _word(needle)
                found |= {
                    path for path in candidates if pattern.search(self.texts[path])
                }
        return found

    def paths_naming_specifically(
        self,
        needles: Iterable[str],
        *,
        always: Iterable[str] = (),
        within: set[str] | None = None,
    ) -> set[str]:
        """Like ``paths_naming``, ignoring names too many test files contain.

        ``always`` names (a full path) are never ignored; ``within`` limits
        the result to those files.
        """

        keep = set(always)
        found: set[str] = set()
        for needle in needles:
            hits = self.paths_naming([needle])
            shared_by = sum(1 for path in hits if _is_test_file(path))
            if needle in keep or shared_by <= MAX_FILES_SHARING_A_NAME:
                found |= hits if within is None else hits & within
        return found

    def paths_importing(self, modules: set[str]) -> set[str]:
        if self._by_import is None:
            self._by_import = {}
            for path, names in self.imports.items():
                for name in names:
                    self._by_import.setdefault(name, set()).add(path)
        found: set[str] = set()
        for module in modules:
            found |= self._by_import.get(module, set())
        return found


def conftest_plugin_modules(root: Path) -> frozenset[str]:
    """Return the files every test session loads through ``pytest_plugins``."""

    found: set[str] = set()
    for conftest in (root / "tests").rglob("conftest.py"):
        try:
            tree = ast.parse(conftest.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "pytest_plugins"
                for target in node.targets
            ):
                for item in ast.walk(node.value):
                    if isinstance(item, ast.Constant) and isinstance(item.value, str):
                        found.add(item.value.replace(".", "/") + ".py")
    return frozenset(found)


# --------------------------------------------------------------------------
# Guards


def looks_like_source_scanning_guard(path: str, text: str) -> bool:
    name = PurePosixPath(path).name
    return bool(
        _GUARD_NAME.search(name)
        or (_GUARD_WALK.search(text) and _GUARD_ROOT.search(text))
    )


def read_guard_manifest(root: Path) -> list[str]:
    lines = (root / GUARD_MANIFEST).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def detected_guards(root: Path) -> list[str]:
    found = []
    for path in sorted((root / "tests").rglob("test_*.py")):
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        if looks_like_source_scanning_guard(relative, text):
            found.append(relative)
    return found


# --------------------------------------------------------------------------
# Selection


@dataclass
class Selection:
    """The tests related to a change, or the reasons it cannot be fast."""

    tests: set[str] = field(default_factory=set)
    full_reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _reference_needles(path: str) -> list[str]:
    """Return the names by which code or a test can refer to a file."""

    pure = PurePosixPath(path)
    needles = [path]
    if not pure.name.startswith("__"):
        needles.append(pure.name)
    parts = pure.parts
    if path.startswith("tests/"):
        # Fixture trees are usually addressed by directory: tests/fixtures/<name>/...
        if len(parts) > 3:
            needles.append(parts[2])
        if len(parts) > 4:
            needles.append(parts[3])
    return [needle for needle in needles if len(needle) >= 4]


def _stem_needles(path: str) -> list[str]:
    """Return a data file's bare stem: loaders build names as stem + suffix."""

    stem = PurePosixPath(path).name.split(".", 1)[0]
    return [stem] if len(stem) >= 8 and not stem.startswith("__") else []


def _module_needles(path: str) -> list[str]:
    module = _module_name(path)
    if not module:
        return []
    if PurePosixPath(path).name == "__init__.py":
        # A package is found through its importers and by its dotted name
        # (``python -m fisheye.intake`` in a subprocess); its directory name
        # alone is too often an ordinary word.
        return [module] if "." in module else []
    return [module.split(".")[-1]]


def select_tests(
    changed_files: Sequence[str],
    index: RepositoryIndex,
    *,
    dependent_depth: int = 1,
    deadline: float | None = None,
) -> Selection:
    """Relate ``changed_files`` to test files. Never returns "nothing" on doubt."""

    selection = Selection()
    plugin_modules = conftest_plugin_modules(index.root)
    tests = set(index.test_files)
    changed_modules: set[str] = set()
    named: set[str] = set()

    if index.unparsed:
        selection.full_reasons.append(
            "cannot parse " + ", ".join(sorted(index.unparsed)[:5])
        )

    def add_module(path: str) -> None:
        changed_modules.update(_import_aliases(path))
        named.update(_module_needles(path))

    for path in sorted(set(changed_files)):
        if deadline is not None and time.monotonic() > deadline:
            selection.full_reasons.append("the selection ran out of time")
            break
        category = classify_changed_file(path, plugin_modules=plugin_modules)
        if category == "infrastructure":
            selection.full_reasons.append(f"CI or test infrastructure changed: {path}")
        elif category == "unknown":
            selection.full_reasons.append(f"cannot classify {path}")
        elif category == "test":
            if path in tests:
                selection.tests.add(path)
            # Other test files import fixtures and helpers from test files.
            selection.tests |= tests & (
                index.paths_importing(_import_aliases(path))
                | index.paths_naming(_module_needles(path))
            )
        elif category == "documentation":
            # Only tests that name the document; tree-wide scans are guards.
            selection.tests |= index.paths_naming_specifically(
                [path, PurePosixPath(path).name], always=[path], within=tests
            )
        elif category in {"source", "script"}:
            add_module(path)
        elif category == "test_support" and path.endswith(".py"):
            referrers = index.paths_naming(_module_needles(path))
            referrers |= index.paths_importing({_module_name(path) or ""})
            referrers.discard(path)
            helpers = {item for item in referrers if item.startswith("tests/")} - tests
            for helper in helpers:
                referrers |= index.paths_naming(_module_needles(helper))
            related = referrers & tests
            if not related:
                directory = str(PurePosixPath(path).parent) + "/"
                related = {item for item in tests if item.startswith(directory)}
            if not related:
                selection.full_reasons.append(f"no test refers to helper {path}")
            selection.tests |= related
        else:  # test_support data, source_data, referenced, optional
            needles = _reference_needles(path)
            if category == "optional" and len(PurePosixPath(path).parts) > 2:
                # Tests put such a folder on sys.path and load scripts from it.
                needles.append(PurePosixPath(path).parts[-2])
            referrers = index.paths_naming_specifically(needles, always=[path])
            imported = False
            if path.endswith(".py"):
                # Its importers are followed below, like any changed module.
                add_module(path)
                imported = bool(index.paths_importing(_import_aliases(path)))
            else:
                # By stem alone only tests count: as a word in source it is
                # too weak a link to treat that module as changed.
                referrers |= index.paths_naming_specifically(
                    _stem_needles(path), within=tests
                )
            referrers.discard(path)
            if category == "source_data" and not referrers:
                directory = str(PurePosixPath(path).parent) + "/"
                referrers = {
                    item
                    for item in index.texts
                    if item.startswith(directory) and "/" not in item[len(directory) :]
                }
            if category == "test_support":
                helpers = {item for item in referrers if item.startswith("tests/")}
                for helper in helpers - tests:
                    referrers |= index.paths_naming(_module_needles(helper))
                if not referrers & tests:
                    directory = str(PurePosixPath(path).parent) + "/"
                    referrers |= {item for item in tests if item.startswith(directory)}
            if not referrers:
                if category != "optional" and not imported:
                    selection.full_reasons.append(f"nothing refers to {path}")
                continue
            selection.tests |= referrers & tests
            for referrer in referrers - tests:
                if not referrer.startswith("tests/"):
                    add_module(referrer)

    if changed_modules:
        # A test depends on a changed module when it imports it, imports a
        # module that imports it (re-exports and thin wrappers), or names it.
        reach = set(changed_modules)
        frontier = set(changed_modules)
        loaded_by_path: set[str] = set()
        for _ in range(dependent_depth):
            importers = index.paths_importing(frontier)
            frontier = set()
            for importer in importers - tests:
                frontier |= _import_aliases(importer) - reach
                name = PurePosixPath(importer).name
                if not importer.startswith(("src/", "tests/")) and not name.startswith(
                    "__"
                ):
                    # Tests load such scripts by file name, not by import.
                    loaded_by_path.add(name)
            if not frontier:
                break
            reach |= frontier
        selection.tests |= index.paths_naming(loaded_by_path) & tests
        selection.tests |= index.paths_importing(reach) & tests
        selection.tests |= index.paths_naming(named) & tests

    selection.full_reasons = sorted(set(selection.full_reasons))
    return selection


# --------------------------------------------------------------------------
# Plan


def _recorded_seconds(root: Path) -> dict[str, float]:
    try:
        payload = json.loads((root / DURATION_BASELINE).read_text(encoding="utf-8"))
        return {
            path: max(0.05, float(record["duration_seconds_p75"]))
            for path, record in payload["files"].items()
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def estimated_seconds(path: str, root: Path, recorded: Mapping[str, float]) -> float:
    """Recorded p75 runtime, else the shards' proxy of one second per kilobyte."""

    if path in recorded:
        return recorded[path]
    try:
        return max(1.0, (root / path).stat().st_size / 1000.0)
    except OSError:
        return 1.0


def split_into_parts(
    files: Sequence[str], seconds: Mapping[str, float]
) -> list[list[str]]:
    """Balance files over as few parts as keep each near the target time."""

    total = sum(seconds[path] for path in files)
    count = min(MAX_FAST_PARTS, max(1, math.ceil(total / TARGET_PART_SECONDS)))
    parts: list[list[str]] = [[] for _ in range(count)]
    loads = [0.0] * count
    for path in sorted(files, key=lambda item: (-seconds[item], item)):
        target = min(range(count), key=lambda item: (loads[item], item))
        parts[target].append(path)
        loads[target] += seconds[path]
    return [sorted(part) for part in parts if part]


@dataclass
class Plan:
    mode: str
    reasons: list[str]
    parts: list[list[str]] = field(default_factory=list)
    selected: int = 0
    guards: int = 0
    estimated_test_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    def as_json(self) -> str:
        return json.dumps(
            {
                "mode": self.mode,
                "reasons": self.reasons,
                "parts": self.parts,
                "selected": self.selected,
                "guards": self.guards,
                "estimated_test_seconds": round(self.estimated_test_seconds, 1),
            },
            sort_keys=True,
            separators=(",", ":"),
        )


def _full(*reasons: str) -> Plan:
    return Plan(mode=MODE_FULL, reasons=list(reasons))


def decide(
    *,
    event_name: str,
    head_ref: str,
    labels: Sequence[str] | None,
    changed_files: Sequence[str] | None,
    root: Path = REPOSITORY_ROOT,
    index: RepositoryIndex | None = None,
    budget_seconds: float = PLAN_BUDGET_SECONDS,
) -> Plan:
    """Return the run's mode and, for a fast run, what it executes."""

    deadline = time.monotonic() + budget_seconds

    if event_name != "pull_request":
        return _full(f"event {event_name or 'unknown'} always runs the full suite")
    if head_ref.startswith(BATCH_BRANCH_PREFIX):
        return _full(f"merge-queue batch branch {head_ref}")
    if labels is None:
        return _full("could not read the pull request's labels")
    if FULL_RUN_LABEL in labels:
        return _full(f"label {FULL_RUN_LABEL}")
    if changed_files is None:
        return _full("could not read the pull request's changed files")
    if len(changed_files) > MAX_CHANGED_FILES:
        return _full(f"{len(changed_files)} changed files")

    plugin_modules = conftest_plugin_modules(root)
    infrastructure = sorted(
        path
        for path in set(changed_files)
        if classify_changed_file(path, plugin_modules=plugin_modules)
        == "infrastructure"
    )
    if infrastructure:
        shown = ", ".join(infrastructure[:5])
        return _full(f"CI or test infrastructure changed: {shown}")

    index = index or RepositoryIndex.build(root)
    selection = select_tests(changed_files, index, deadline=deadline)
    if selection.full_reasons:
        return _full(*selection.full_reasons[:10])

    try:
        guards = [path for path in read_guard_manifest(root) if (root / path).is_file()]
    except OSError:
        return _full(f"cannot read {GUARD_MANIFEST}")
    if not guards:
        return _full(f"{GUARD_MANIFEST} lists no test file")

    recorded = _recorded_seconds(root)
    all_tests = index.test_files
    files = sorted(set(guards) | selection.tests)
    seconds = {path: estimated_seconds(path, root, recorded) for path in files}
    suite = sum(estimated_seconds(path, root, recorded) for path in all_tests)
    total = sum(seconds.values())
    if suite and total > FULL_ABOVE_FRACTION_OF_SUITE * suite:
        return _full(
            f"the related tests are {100 * total / suite:.0f}% of the suite "
            f"({len(files)} files)"
        )
    plan = Plan(
        mode=MODE_FAST,
        reasons=[
            f"{len(selection.tests)} related test files and {len(guards)} guard files"
        ],
        parts=split_into_parts(files, seconds),
        selected=len(selection.tests),
        guards=len(guards),
        estimated_test_seconds=total,
        notes=selection.notes,
    )
    if len(plan.as_json().encode("utf-8")) > MAX_PLAN_BYTES:
        return _full(f"the fast plan for {len(files)} files is too large to pass on")
    return plan


# --------------------------------------------------------------------------
# GitHub context


def _gh_lines(arguments: Sequence[str]) -> list[str] | None:
    try:
        output = subprocess.run(
            ["gh", "api", "--hostname", "github.com", *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line for line in output.splitlines() if line.strip()]


def pull_request_labels(repository: str, number: str) -> list[str] | None:
    """Read the labels now, so a label added before a re-run counts."""

    return _gh_lines(
        [f"repos/{repository}/pulls/{number}", "--jq", ".labels[].name"]
    )


def pull_request_changed_files(repository: str, number: str) -> list[str] | None:
    return _gh_lines(
        [
            "--paginate",
            f"repos/{repository}/pulls/{number}/files?per_page=100",
            "--jq",
            ".[] | .filename, (.previous_filename // empty)",
        ]
    )


def _pull_request_number(event_path: str | None) -> str | None:
    try:
        payload = json.loads(Path(event_path or "").read_text(encoding="utf-8"))
        number = payload["pull_request"]["number"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return str(number) if type(number) is int and number > 0 else None


# --------------------------------------------------------------------------
# Commands


def _command_plan(args: argparse.Namespace) -> int:
    env = os.environ
    event = args.event or env.get("GITHUB_EVENT_NAME", "")
    head_ref = args.head_ref if args.head_ref is not None else env.get("GITHUB_HEAD_REF", "")
    labels: list[str] | None
    changed: list[str] | None
    if args.changed_files_from is not None:
        labels = list(args.label)
        changed = [
            line.strip()
            for line in args.changed_files_from.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif event == "pull_request":
        number = _pull_request_number(env.get("GITHUB_EVENT_PATH"))
        repository = env.get("GITHUB_REPOSITORY", "")
        labels = pull_request_labels(repository, number) if number else None
        changed = pull_request_changed_files(repository, number) if number else None
        if changed is not None and not changed:
            changed = None  # a pull request with no files was not read correctly
    else:
        labels, changed = [], []
    plan = decide(
        event_name=event,
        head_ref=head_ref,
        labels=labels,
        changed_files=changed,
        root=args.repo_root,
    )
    print(f"CI mode: {plan.mode}")
    for reason in plan.reasons:
        print(f"  {reason}")
    if plan.mode == MODE_FAST:
        print(
            f"  {len(plan.parts)} part(s), about "
            f"{plan.estimated_test_seconds / 60:.1f} test-minutes in total"
        )
        for number, part in enumerate(plan.parts):
            print(f"  part {number}: {len(part)} files")
    output = env.get("GITHUB_OUTPUT")
    if output and not args.no_output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"mode={plan.mode}\n")
            handle.write(f"reason={'; '.join(plan.reasons)[:500]}\n".replace("\r", " "))
            handle.write(
                "parts=" + json.dumps(list(range(max(1, len(plan.parts))))) + "\n"
            )
            handle.write(f"plan={plan.as_json()}\n")
    if args.json:
        print(plan.as_json())
    return 0


def _pytest_command(files: Sequence[str]) -> list[str]:
    return [
        sys.executable, "-m", "pytest", "-q", "-m", "not gpu",
        "--durations=25", "--durations-min=1.0", *files,
    ]


def run_part(plan: Mapping[str, object], index: int, *, run=subprocess.call) -> int:
    """Run one part of a fast plan; isolated files get their own process."""

    if plan.get("mode") != MODE_FAST:
        print("ci_select_tests: this is not a fast plan", file=sys.stderr)
        return 1
    parts = plan.get("parts")
    if not isinstance(parts, list) or not 0 <= index < len(parts) or not parts[index]:
        print(f"ci_select_tests: the plan has no part {index}", file=sys.stderr)
        return 1
    files = [str(path) for path in parts[index]]
    isolated = [path for path in files if path in ISOLATED_TEST_FILES]
    together = [path for path in files if path not in ISOLATED_TEST_FILES]
    failed = False
    for group in ([path] for path in isolated):
        failed |= run(_pytest_command(group), cwd=REPOSITORY_ROOT) not in (0, 5)
    if together:
        # Exit code 5 means every collected test was deselected (all gpu).
        failed |= run(_pytest_command(together), cwd=REPOSITORY_ROOT) not in (0, 5)
    return 1 if failed else 0


def _command_run_part(args: argparse.Namespace) -> int:
    try:
        plan = json.loads(os.environ["CI_FAST_PLAN"])
    except (KeyError, ValueError):
        print("ci_select_tests: CI_FAST_PLAN is missing or unreadable", file=sys.stderr)
        return 1
    return run_part(plan, args.index)


def fast_gate(mode: str, needs: object) -> tuple[int, str]:
    """Return the exit code and message of the ``ci-fast`` job."""

    if mode != MODE_FAST:
        return 1, f"ci-fast: FAIL: the run's mode is {mode or 'unknown'!r}, not fast"
    if not isinstance(needs, dict) or not needs:
        return 1, "ci-fast: FAIL: missing job results"
    failed = sorted(
        name
        for name, job in needs.items()
        if not isinstance(job, dict) or job.get("result") != "success"
    )
    if failed:
        return 1, f"ci-fast: FAIL: not successful: {', '.join(failed)}"
    return 0, (
        "ci-fast: PASS: the static checks, the guard tests and the related "
        f"tests passed. {FAST_NOT_MERGE_EVIDENCE}"
    )


def _command_gate(_: argparse.Namespace) -> int:
    try:
        needs = json.loads(os.environ.get("CI_FAST_NEEDS", ""))
    except ValueError:
        needs = None
    code, message = fast_gate(os.environ.get("CI_MODE", ""), needs)
    print(message, file=sys.stderr if code else sys.stdout)
    return code


GUARD_MANIFEST_HEADER = """\
# Source-scanning guard tests: test files that walk or parse the repository
# (source, scripts, docs, workflows) instead of exercising one module, so a
# change to any file can break them. Every fast CI run executes all of them.
#
# This file is the one owner of that list. Add a test file here when it scans
# the tree; tests/unit/fisheye/test_ci_select_tests.py fails when a test file
# that looks like one is missing. Regenerate the detected part with:
#   scripts/py scripts/ci_select_tests.py guards --write
# (it keeps every existing entry that still exists and adds new detections).
"""


def _command_guards(args: argparse.Namespace) -> int:
    root = args.repo_root
    detected = set(detected_guards(root))
    try:
        listed = set(read_guard_manifest(root))
    except OSError:
        listed = set()
    if args.write:
        kept = {path for path in listed if (root / path).is_file()}
        body = "\n".join(sorted(kept | detected))
        (root / GUARD_MANIFEST).write_text(
            GUARD_MANIFEST_HEADER + body + "\n", encoding="utf-8"
        )
        return 0
    missing = sorted(detected - listed)
    stale = sorted(path for path in listed if not (root / path).is_file())
    for path in missing:
        print(f"not listed in {GUARD_MANIFEST}: {path}")
    for path in stale:
        print(f"listed in {GUARD_MANIFEST} but absent: {path}")
    return 1 if missing or stale else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo-root", type=Path, default=REPOSITORY_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="decide the mode and the fast plan")
    plan.add_argument("--event")
    plan.add_argument("--head-ref")
    plan.add_argument("--label", action="append", default=[])
    plan.add_argument("--changed-files-from", type=Path)
    plan.add_argument("--json", action="store_true")
    plan.add_argument("--no-output", action="store_true")
    plan.set_defaults(handler=_command_plan)

    part = commands.add_parser("run-part", help="run one part of CI_FAST_PLAN")
    part.add_argument("--index", type=int, required=True)
    part.set_defaults(handler=_command_run_part)

    gate = commands.add_parser("gate", help="the ci-fast job")
    gate.set_defaults(handler=_command_gate)

    guards = commands.add_parser("guards", help="check or rewrite the guard list")
    guards.add_argument("--write", action="store_true")
    guards.set_defaults(handler=_command_guards)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
