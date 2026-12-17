"""Keep pytest away from the live Palette registry.

On a workstation checkout, ``RegistryPaths.from_env`` falls back to
``configs/fisheye/registry.yaml``, which names the live registry, and several
modules default to that path outright. A test that reached one of them
without an explicit registry opened production: on 2026-11-22 a test run
applied an unmerged migration (079) to the live registry.

Two layers:

1. ``PALETTE_REGISTRY_PATH`` points at a per-process temporary registry for
   the whole session, so the ``from_env`` fallback never reaches the config.
2. ``sqlite3.connect`` refuses any database inside a protected registry
   directory (the configured registry's directory and the canonical
   ``/groups`` registries directory), read-only URIs included. The refusal is
   recorded, so a test fails by name even when the code under test swallows the
   exception.

Subprocesses inherit layer 1 only.

The same two layers cover the live labeling store,
``~/.palette/labeling_work.sqlite``. ``LabelingStore`` and the labeling CLI fall
back to it when no store is named, and opening it runs every additive
migration in the checked-out code: on 2026-12-09 a test that ran a CLI command
without ``--store`` added an unmerged column and index to the live store while
it was in use. ``PALETTE_LABELING_STORE_PATH`` points at a session temporary,
and a connect to the live file itself is refused.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, List
from urllib.parse import unquote, urlsplit

import pytest
import yaml

CANONICAL_REGISTRY_DIR = Path("/groups/johnson/johnsonlab/jeremy/registries")
# fisheye.labeling.assignment_store.DEFAULT_STORE_PATH, resolved once at import
# so a test that changes HOME cannot move the protection off the real file.
LIVE_LABELING_STORE = Path("~/.palette/labeling_work.sqlite").expanduser()
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REAL_CONNECT = sqlite3.connect
_VIOLATIONS: List[str] = []


class LiveRegistryAccessError(RuntimeError):
    """A test tried to open a database in a protected registry directory."""


def _configured_registry_dir() -> Path | None:
    config = _REPO_ROOT / "configs" / "fisheye" / "registry.yaml"
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    value = data.get("registry_path") if isinstance(data, dict) else None
    if not value and isinstance(data, dict) and isinstance(data.get("registry"), dict):
        value = data["registry"].get("path")
    if not value:
        return None
    path = Path(value)
    return (path if path.is_absolute() else config.parent / path).parent


def protected_registry_dirs() -> tuple[str, ...]:
    dirs = {os.path.realpath(CANONICAL_REGISTRY_DIR)}
    configured = _configured_registry_dir()
    if configured is not None:
        dirs.add(os.path.realpath(configured))
    return tuple(sorted(dirs))


_PROTECTED = protected_registry_dirs()
_PROTECTED_FILES = (os.path.realpath(LIVE_LABELING_STORE),)


def _database_path(database: Any) -> str | None:
    """The file a connect would open, read conservatively.

    ``uri`` is deliberately ignored: a ``file:`` string is parsed whether or not
    SQLite will treat it as a URI, and any other string is a path either way
    (with ``uri=True`` SQLite opens a non-``file:`` string as a plain filename).
    """

    if isinstance(database, bytes):
        database = os.fsdecode(database)
    text = os.fspath(database) if isinstance(database, (str, os.PathLike)) else None
    if not text or text == ":memory:":
        return None
    if text.startswith("file:"):
        path = unquote(urlsplit(text).path)
        if not path or path == ":memory:" or "mode=memory" in text:
            return None
        text = path
    return os.path.realpath(text)


def is_protected(database: Any) -> bool:
    path = _database_path(database)
    return path is not None and (
        path in _PROTECTED_FILES
        or any(path == root or path.startswith(root + os.sep) for root in _PROTECTED)
    )


def _guarded_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
    if is_protected(database):
        message = (
            f"test opened {database!r}, a production database (protected registry "
            f"directories {_PROTECTED}, live labeling store {_PROTECTED_FILES}); "
            "pass an explicit temporary path"
        )
        _VIOLATIONS.append(message)
        raise LiveRegistryAccessError(message)
    return _REAL_CONNECT(database, *args, **kwargs)


_TEST_START = [0]


def take_violations() -> List[str]:
    """Return and clear the current test's refusals (for tests that trigger one on purpose).

    Refusals recorded outside any test (collection, imports) stay recorded and
    fail the session.
    """

    taken = _VIOLATIONS[_TEST_START[0]:]
    del _VIOLATIONS[_TEST_START[0]:]
    return taken


def pytest_configure(config: pytest.Config) -> None:
    current = os.environ.get("PALETTE_REGISTRY_PATH")
    if current and is_protected(current):
        raise pytest.UsageError(
            f"PALETTE_REGISTRY_PATH={current} is a protected registry; tests must not use it."
        )
    current_store = os.environ.get("PALETTE_LABELING_STORE_PATH")
    if current_store and is_protected(current_store):
        raise pytest.UsageError(
            f"PALETTE_LABELING_STORE_PATH={current_store} is the live labeling store; "
            "tests must not use it."
        )
    session_dir = Path(tempfile.mkdtemp(prefix="palette-pytest-registry-"))
    os.environ["PALETTE_REGISTRY_PATH"] = str(session_dir / "palette_registry.sqlite")
    # Not created: code that opens the default store only when it exists finds
    # nothing, and code that opens it regardless gets an empty temporary store.
    os.environ["PALETTE_LABELING_STORE_PATH"] = str(session_dir / "labeling_work.sqlite")
    # Labeling emails read the operator's fixed-server roster; tests must not
    # pick up the real one from the home directory.
    os.environ["PALETTE_LABELING_FIXED_ROSTER"] = str(session_dir / "labeling_fixed_servers.tsv")
    sqlite3.connect = _guarded_connect  # type: ignore[assignment]


def pytest_unconfigure(config: pytest.Config) -> None:
    sqlite3.connect = _REAL_CONNECT  # type: ignore[assignment]


@pytest.fixture(autouse=True)
def _no_live_registry_access():
    _TEST_START[0] = len(_VIOLATIONS)
    yield
    violations = take_violations()
    if violations:
        pytest.fail("live registry access refused:\n" + "\n".join(violations), pytrace=False)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _VIOLATIONS and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if _VIOLATIONS:
        terminalreporter.section("live registry access refused outside a test")
        for message in _VIOLATIONS:
            terminalreporter.line(message)
