"""Run inventory: one registry row per Zarr run, family and dataset scan.

Migration 086 adds three tables, all owned here. They are a projection of the
analysis Zarrs, which stay the source of truth; ``zarr_run_scans.scanned_utc``
says how old the projection of each dataset is.

``zarr_run_scans``
    One row per dataset: the receipt of its latest scan (``ok``,
    ``zarr_missing``, ``root_unreadable``, or ``error`` for a scan that raised
    in a caller that records the failure instead of propagating it).

``zarr_run_families``
    One row per (dataset, run family). The family's selector attributes are
    copied verbatim. ``selected_run`` is ``authoritative_run``, else
    ``latest_complete``, else ``latest``, else NULL; ``selected_by`` names
    which. There is no sorted-last fallback. "Selected" means only that the
    family's selector names the run; it is not a scientific acceptance claim.

``zarr_runs``
    One row per run. ``counts_as_complete`` is decided by
    :mod:`fisheye.shared.zarr_run_completion` (a parent stamped with a
    completion epoch requires the completion marker; an unstamped legacy parent
    accepts unmarked runs), never re-derived here.

The only writer is :meth:`RegistryRunInventoryMixin.replace_dataset_run_inventory`,
which replaces one dataset's rows in all three tables in one transaction.

The scanner (:func:`scan_dataset_run_inventory`) reads only ``zarr.json``
files and directory listings. It opens nothing for writing and reads no chunk.

Which families are scanned
    Root ``*_runs`` groups, ``analysis/*_runs`` groups, and any other path a
    stage names in :data:`fisheye.registry.stage_catalog.STAGE_SPECS`
    ``artifact_families`` (for example ``analysis/arena_geometry_selection``)
    when present. A family child named ``online``, ``offline`` or ``provider``
    that carries no run-completion marker and holds group children is a run
    scope, as in ``analysis/track_kinematics_runs/provider/<run>``; it becomes
    its own family row (``family_path`` ends in the scope name) because its
    selector and completion-epoch attributes are its own.

How ``stage_id`` is assigned
    From ``STAGE_SPECS[*].artifact_families``; a glob entry maps its run
    parent (the path before the first ``*`` component). A run parent that no
    catalog entry names but that :data:`fisheye.shared.stage_run_groups.STAGE_RUN_PARENTS`
    maps to exactly one catalog stage id (``tracking_runs`` to ``tracks``,
    ``background_runs`` to ``background``, ``refined_runs`` and
    ``keypoints_refined_runs``) takes that stage. A scoped family takes its
    base family's stage. Anything else is NULL.

CLI (``__main__.py`` in this package, so ``-m`` does not re-import the module
that :mod:`fisheye.registry.db` already imported for the mixin)::

    python -m fisheye.registry.run_inventory scan (--all | --recording NAME | --dataset ID)
        [--registry PATH] [--apply] [--json] [--workers N]

Without ``--apply`` the command is read-only (registry opened ``?mode=ro``)
and reports, per dataset, the families and runs that a write would add, remove
or change. ``--apply`` refuses (exit 1) when the registry's ``user_version`` is
not this code's latest migration, so it never migrates the registry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from fisheye.shared.batch_logging import utc_now
from fisheye.shared.stage_run_groups import STAGE_RUN_PARENTS
from fisheye.shared.zarr_run_completion import (
    AUTHORITATIVE_RUN_ATTR,
    COMPLETION_EPOCH_ATTR,
    RUN_COMPLETED_AT_ATTR,
    RUN_COMPLETION_CONTRACT_ATTR,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_LATEST_COMPLETE_ATTR,
    RUN_LATEST_PENDING_ATTR,
    RUN_STARTED_AT_ATTR,
    MissingCompletionEpochError,
    is_run_complete_in_parent_attrs,
)

from ..stage_catalog import STAGE_BY_ID, STAGE_SPECS

if TYPE_CHECKING:
    from ..db import Registry

SCANS_TABLE = "zarr_run_scans"
FAMILIES_TABLE = "zarr_run_families"
RUNS_TABLE = "zarr_runs"
RUN_INVENTORY_TABLES: tuple[str, ...] = (SCANS_TABLE, FAMILIES_TABLE, RUNS_TABLE)

SCAN_STATUS_OK = "ok"
SCAN_STATUS_ZARR_MISSING = "zarr_missing"
SCAN_STATUS_ROOT_UNREADABLE = "root_unreadable"
SCAN_STATUS_ERROR = "error"
SCAN_STATUSES: tuple[str, ...] = (
    SCAN_STATUS_OK,
    SCAN_STATUS_ZARR_MISSING,
    SCAN_STATUS_ROOT_UNREADABLE,
    SCAN_STATUS_ERROR,
)
SELECTED_BY_VALUES: tuple[str, ...] = (AUTHORITATIVE_RUN_ATTR, RUN_LATEST_COMPLETE_ATTR, "latest")
# completion_status of a run without palette_run_completion_status, and of a
# run whose zarr.json could not be read (that run never counts as complete).
UNMARKED_COMPLETION_STATUS = "unmarked"
UNREADABLE_COMPLETION_STATUS = "unreadable"
RUN_SCOPE_NAMES: frozenset[str] = frozenset({"online", "offline", "provider"})
# Run attributes copied into zarr_runs.attrs_json, keyed by the family's last
# path component (without a scope).
RUN_ATTRS_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "swim_bout_runs": (
        "detection_method",
        "default_signal_id",
        "exponential_tau_s",
        "detection_signal_schema_id",
        "fps",
    ),
    "body_frame_runs": ("heading_recipe", "keypoint_authority"),
}
DEFAULT_REGISTRY_PATH = Path("/groups/johnson/johnsonlab/jeremy/registries/palette_registry.sqlite")
DEFAULT_WORKERS = 16
_ZARR_JSON = "zarr.json"

SCAN_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "zarr_path",
    "scan_status",
    "scanned_utc",
    "scanner_version",
    "family_count",
    "run_count",
    "error",
)
FAMILY_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "family_path",
    "stage_id",
    "latest",
    "latest_complete",
    "latest_pending",
    "authoritative_run",
    "completion_epoch",
    "selected_run",
    "selected_by",
    "run_count",
    "complete_run_count",
    "scanned_utc",
)
RUN_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "family_path",
    "run_name",
    "completion_status",
    "counts_as_complete",
    "is_selected",
    "started_utc",
    "completed_utc",
    "stage_selector_eligible",
    "production_candidate",
    "attrs_json",
    "scanned_utc",
)

_SCAN_STATUS_SQL = ", ".join(f"'{value}'" for value in SCAN_STATUSES)
_SELECTED_BY_SQL = ", ".join(f"'{value}'" for value in SELECTED_BY_VALUES)

SCANS_TABLE_SQL = f"""
            CREATE TABLE IF NOT EXISTS zarr_run_scans (
                dataset_id TEXT PRIMARY KEY,
                zarr_path TEXT NOT NULL,
                scan_status TEXT NOT NULL,
                scanned_utc TEXT NOT NULL,
                scanner_version TEXT NOT NULL,
                family_count INTEGER NOT NULL DEFAULT 0,
                run_count INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                CHECK(scan_status IN ({_SCAN_STATUS_SQL})),
                CHECK(length(trim(zarr_path)) > 0),
                CHECK(length(trim(scanner_version)) > 0),
                CHECK(family_count >= 0 AND run_count >= 0),
                CHECK((scan_status = 'ok') = (error IS NULL)),
                CHECK(scan_status = 'ok' OR (family_count = 0 AND run_count = 0)),
                FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
            );
"""

FAMILIES_TABLE_SQL = f"""
            CREATE TABLE IF NOT EXISTS zarr_run_families (
                dataset_id TEXT NOT NULL,
                family_path TEXT NOT NULL,
                stage_id TEXT,
                latest TEXT,
                latest_complete TEXT,
                latest_pending TEXT,
                authoritative_run TEXT,
                completion_epoch INTEGER,
                selected_run TEXT,
                selected_by TEXT,
                run_count INTEGER NOT NULL,
                complete_run_count INTEGER NOT NULL,
                scanned_utc TEXT NOT NULL,
                PRIMARY KEY(dataset_id, family_path),
                CHECK(length(trim(family_path)) > 0),
                CHECK(selected_by IS NULL OR selected_by IN ({_SELECTED_BY_SQL})),
                CHECK((selected_run IS NULL) = (selected_by IS NULL)),
                CHECK(run_count >= 0),
                CHECK(complete_run_count >= 0 AND complete_run_count <= run_count),
                FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
            );
"""

RUNS_TABLE_SQL = """
            CREATE TABLE IF NOT EXISTS zarr_runs (
                dataset_id TEXT NOT NULL,
                family_path TEXT NOT NULL,
                run_name TEXT NOT NULL,
                completion_status TEXT NOT NULL,
                counts_as_complete INTEGER NOT NULL,
                is_selected INTEGER NOT NULL,
                started_utc TEXT,
                completed_utc TEXT,
                stage_selector_eligible INTEGER,
                production_candidate INTEGER,
                attrs_json TEXT,
                scanned_utc TEXT NOT NULL,
                PRIMARY KEY(dataset_id, family_path, run_name),
                CHECK(length(trim(run_name)) > 0),
                CHECK(length(trim(completion_status)) > 0),
                CHECK(counts_as_complete IN (0, 1)),
                CHECK(is_selected IN (0, 1)),
                CHECK(attrs_json IS NULL OR json_valid(attrs_json)),
                FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
            );
"""

RUN_INVENTORY_TABLE_SQL: tuple[str, ...] = (SCANS_TABLE_SQL, FAMILIES_TABLE_SQL, RUNS_TABLE_SQL)

# The primary keys lead with dataset_id, so per-dataset reads and the
# whole-dataset DELETE are already indexed.
RUN_INVENTORY_INDEX_SQL: tuple[str, ...] = (
    """
            CREATE INDEX IF NOT EXISTS idx_zarr_run_families_stage
            ON zarr_run_families(stage_id, dataset_id);
""",
    """
            CREATE INDEX IF NOT EXISTS idx_zarr_run_families_family
            ON zarr_run_families(family_path, dataset_id);
""",
    """
            CREATE INDEX IF NOT EXISTS idx_zarr_runs_family
            ON zarr_runs(family_path, run_name);
""",
)


# --- stage mapping -------------------------------------------------------------


def _catalog_run_parent(family: str) -> str | None:
    parts = [part for part in str(family).strip("/").split("/") if part]
    for index, part in enumerate(parts):
        if "*" in part:
            parts = parts[:index]
            break
    return "/".join(parts) or None


def _build_family_stage_map() -> dict[str, str]:
    claims: dict[str, set[str]] = {}
    for spec in STAGE_SPECS:
        for family in spec.artifact_families:
            path = _catalog_run_parent(family)
            if path:
                claims.setdefault(path, set()).add(spec.id)
    catalog_paths = set(claims)
    supplement: dict[str, set[str]] = {}
    for stage_id, parents in STAGE_RUN_PARENTS.items():
        if stage_id not in STAGE_BY_ID:
            continue
        for parent in parents:
            path = str(parent).strip("/")
            if path and path not in catalog_paths:
                supplement.setdefault(path, set()).add(stage_id)
    claims.update(supplement)
    # A path two stages claim has no single stage: it reads NULL.
    return {path: next(iter(ids)) for path, ids in claims.items() if len(ids) == 1}


FAMILY_STAGE_MAP: dict[str, str] = _build_family_stage_map()


def _base_family(family_path: str) -> str:
    """The family path without a trailing run scope (``.../provider`` -> ``...``)."""

    path = str(family_path).strip("/")
    base, _, last = path.rpartition("/")
    if base and last in RUN_SCOPE_NAMES and path not in FAMILY_STAGE_MAP:
        return base
    return path


def stage_id_for_family(family_path: str) -> str | None:
    """Catalog stage of a family path, or None. A scoped family maps through its base."""

    path = str(family_path).strip("/")
    return FAMILY_STAGE_MAP.get(path) or FAMILY_STAGE_MAP.get(_base_family(path))


# --- metadata reading (zarr.json only) ---------------------------------------------


@dataclass(frozen=True)
class _Node:
    node_type: str | None
    attrs: dict[str, Any] | None
    error: str | None = None

    @property
    def readable(self) -> bool:
        return self.error is None


def _read_node(directory: Path) -> _Node:
    path = directory / _ZARR_JSON
    try:
        with open(path, "rb") as handle:
            payload = json.loads(handle.read())
    except FileNotFoundError:
        return _Node(None, None, f"{path} does not exist")
    except (OSError, ValueError) as exc:
        return _Node(None, None, f"{path}: {type(exc).__name__}: {exc}")
    if not isinstance(payload, Mapping):
        return _Node(None, None, f"{path}: top level is not a JSON object")
    attrs = payload.get("attributes")
    if attrs is None:
        attrs = {}
    if not isinstance(attrs, Mapping):
        return _Node(payload.get("node_type"), None, f"{path}: attributes is not an object")
    return _Node(
        str(payload.get("node_type")) if payload.get("node_type") is not None else None,
        dict(attrs),
    )


def _child_node_dirs(directory: Path) -> list[str]:
    """Sorted names of child directories holding a zarr.json (Zarr v3 nodes)."""

    try:
        entries = list(os.scandir(directory))
    except OSError:
        return []
    names = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_dir() and os.path.exists(os.path.join(entry.path, _ZARR_JSON)):
                names.append(entry.name)
        except OSError:
            continue
    return sorted(names)


def _child_dirs(directory: Path) -> list[str]:
    try:
        return sorted(
            entry.name
            for entry in os.scandir(directory)
            if not entry.name.startswith(".") and entry.is_dir()
        )
    except OSError:
        return []


# --- value normalization ---------------------------------------------------------


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _compact_json(value: Any) -> str:
    return json.dumps(_finite(value), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def _name(value: Any) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else _compact_json(value)
    text = text.strip()
    return text or None


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _flag(value: Any) -> Any:
    """A marker attribute verbatim: bool -> 0/1, absent -> NULL, anything else as JSON text."""

    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    return _compact_json(value)


def _selection(attrs: Mapping[str, Any]) -> tuple[str | None, str | None]:
    for key in SELECTED_BY_VALUES:
        name = _name(attrs.get(key))
        if name is not None:
            return name, key
    return None, None


def _counts_as_complete(
    parent_attrs: Mapping[str, Any] | None,
    run_attrs: Mapping[str, Any],
    *,
    store_attrs: Mapping[str, Any],
) -> bool:
    if parent_attrs is None:
        # Parent metadata unreadable: its epoch is unknown, so an unmarked run
        # is not accepted (fail closed).
        return is_run_complete_in_parent_attrs(
            {}, run_attrs, legacy_default=False, record_legacy_acceptance=False
        )
    try:
        return is_run_complete_in_parent_attrs(
            parent_attrs, run_attrs, record_legacy_acceptance=False, store_attrs=store_attrs
        )
    except MissingCompletionEpochError:
        # Post-cutover store whose parent lacks an epoch: the owner refuses the
        # legacy default, so an unmarked run does not count.
        return is_run_complete_in_parent_attrs(
            parent_attrs, run_attrs, legacy_default=False, record_legacy_acceptance=False
        )


def _is_run_scope(name: str, node: _Node, directory: Path) -> bool:
    if name not in RUN_SCOPE_NAMES or node.node_type != "group" or node.attrs is None:
        return False
    if RUN_COMPLETION_STATUS_ATTR in node.attrs or RUN_COMPLETION_CONTRACT_ATTR in node.attrs:
        return False
    return bool(_child_node_dirs(directory))


# --- scanner ---------------------------------------------------------------------


@dataclass(frozen=True)
class RunInventoryScan:
    """One dataset's scan: row dicts ready for ``replace_dataset_run_inventory``."""

    dataset_id: str
    scan: dict[str, Any]
    families: tuple[dict[str, Any], ...]
    runs: tuple[dict[str, Any], ...]


@lru_cache(maxsize=1)
def scanner_version() -> str:
    """Code commit of this scanner (``<sha>``, ``<sha>+dirty`` or ``unknown``)."""

    try:
        from fisheye.shared.run_provenance import git_identity

        identity = git_identity()
    except Exception:  # pragma: no cover - identity is best effort
        return "unknown"
    sha = identity.get("git_sha")
    if not sha:
        return "unknown"
    return f"{sha}+dirty" if identity.get("git_dirty") else str(sha)


def _discover_family_paths(root: Path) -> list[str]:
    paths: set[str] = set()
    for name in _child_dirs(root):
        if name != "analysis" and name.endswith("_runs"):
            paths.add(name)
    analysis = root / "analysis"
    if analysis.is_dir():
        for name in _child_dirs(analysis):
            if name.endswith("_runs"):
                paths.add(f"analysis/{name}")
    for path in FAMILY_STAGE_MAP:
        if path not in paths and (root / path).is_dir():
            paths.add(path)
    # Only Zarr nodes are families; a bare directory is not.
    return sorted(path for path in paths if (root / path / _ZARR_JSON).exists())


def _run_children(directory: Path, names: Iterable[str]) -> list[tuple[str, _Node]]:
    children = []
    for name in names:
        node = _read_node(directory / name)
        if node.readable and node.node_type != "group":
            continue  # an array beside the runs is not a run
        children.append((name, node))
    return children


def _scan_family(
    *,
    dataset_id: str,
    family_path: str,
    directory: Path,
    node: _Node,
    run_names: Iterable[str],
    store_attrs: Mapping[str, Any],
    scanned_utc: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    parent_attrs = node.attrs if node.readable else None
    attrs = parent_attrs or {}
    selected_run, selected_by = _selection(attrs)
    allowlist = RUN_ATTRS_ALLOWLIST.get(_base_family(family_path).rsplit("/", 1)[-1], ())
    runs: list[dict[str, Any]] = []
    for name, run_node in _run_children(directory, run_names):
        if run_node.readable:
            run_attrs = run_node.attrs or {}
            status = _name(run_attrs.get(RUN_COMPLETION_STATUS_ATTR)) or UNMARKED_COMPLETION_STATUS
            complete = _counts_as_complete(parent_attrs, run_attrs, store_attrs=store_attrs)
            kept = {key: run_attrs[key] for key in allowlist if key in run_attrs}
        else:
            run_attrs, status, complete, kept = {}, UNREADABLE_COMPLETION_STATUS, False, {}
        runs.append(
            {
                "dataset_id": dataset_id,
                "family_path": family_path,
                "run_name": name,
                "completion_status": status,
                "counts_as_complete": int(bool(complete)),
                "is_selected": int(selected_run is not None and name == selected_run),
                "started_utc": _name(run_attrs.get(RUN_STARTED_AT_ATTR)),
                "completed_utc": _name(run_attrs.get(RUN_COMPLETED_AT_ATTR)),
                "stage_selector_eligible": _flag(run_attrs.get("stage_selector_eligible")),
                "production_candidate": _flag(run_attrs.get("production_candidate")),
                "attrs_json": _compact_json(kept) if kept else None,
                "scanned_utc": scanned_utc,
            }
        )
    family = {
        "dataset_id": dataset_id,
        "family_path": family_path,
        "stage_id": stage_id_for_family(family_path),
        "latest": _name(attrs.get("latest")),
        "latest_complete": _name(attrs.get(RUN_LATEST_COMPLETE_ATTR)),
        "latest_pending": _name(attrs.get(RUN_LATEST_PENDING_ATTR)),
        "authoritative_run": _name(attrs.get(AUTHORITATIVE_RUN_ATTR)),
        "completion_epoch": _int_or_none(attrs.get(COMPLETION_EPOCH_ATTR)),
        "selected_run": selected_run,
        "selected_by": selected_by,
        "run_count": len(runs),
        "complete_run_count": sum(row["counts_as_complete"] for row in runs),
        "scanned_utc": scanned_utc,
    }
    return family, runs


def _scan_families(
    root: Path, *, dataset_id: str, store_attrs: Mapping[str, Any], scanned_utc: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    families: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    common = {"dataset_id": dataset_id, "store_attrs": store_attrs, "scanned_utc": scanned_utc}
    for family_path in _discover_family_paths(root):
        directory = root / family_path
        node = _read_node(directory)
        if node.readable and node.node_type != "group":
            # An array family (e.g. raw_video/images_ds) is present but holds no runs.
            family, _ = _scan_family(
                family_path=family_path, directory=directory, node=node, run_names=(), **common
            )
            families.append(family)
            continue
        children = _child_node_dirs(directory)
        scopes = [
            name for name in children
            if _is_run_scope(name, _read_node(directory / name), directory / name)
        ]
        direct = [name for name in children if name not in scopes]
        if direct or not scopes:
            family, family_runs = _scan_family(
                family_path=family_path, directory=directory, node=node, run_names=direct, **common
            )
            families.append(family)
            runs.extend(family_runs)
        for scope in scopes:
            scope_dir = directory / scope
            family, family_runs = _scan_family(
                family_path=f"{family_path}/{scope}", directory=scope_dir,
                node=_read_node(scope_dir), run_names=_child_node_dirs(scope_dir), **common
            )
            families.append(family)
            runs.extend(family_runs)
    return families, runs


def scan_dataset_run_inventory(
    zarr_path: str | Path,
    *,
    dataset_id: str,
    scanned_utc: str | None = None,
    version: str | None = None,
) -> RunInventoryScan:
    """Scan one analysis Zarr's run families from ``zarr.json`` files, read-only.

    Never raises for a missing Zarr or an unreadable root ``zarr.json``: those
    give a scan row with ``scan_status`` ``zarr_missing`` or
    ``root_unreadable`` and no families or runs. ``scanned_utc`` and
    ``version`` default to now and :func:`scanner_version`.
    """

    dataset_id = str(dataset_id)
    root = Path(zarr_path)
    scanned_utc = scanned_utc or utc_now()
    scan: dict[str, Any] = {
        "dataset_id": dataset_id,
        "zarr_path": str(zarr_path),
        "scan_status": SCAN_STATUS_OK,
        "scanned_utc": scanned_utc,
        "scanner_version": version or scanner_version(),
        "family_count": 0,
        "run_count": 0,
        "error": None,
    }
    if not root.is_dir():
        scan.update(
            scan_status=SCAN_STATUS_ZARR_MISSING,
            error=f"{root} is not a directory" if root.exists() else f"{root} does not exist",
        )
        return RunInventoryScan(dataset_id, scan, (), ())
    root_node = _read_node(root)
    if not root_node.readable or root_node.node_type != "group":
        scan.update(
            scan_status=SCAN_STATUS_ROOT_UNREADABLE,
            error=root_node.error or f"{root / _ZARR_JSON}: node_type is {root_node.node_type!r}, not 'group'",
        )
        return RunInventoryScan(dataset_id, scan, (), ())
    families, runs = _scan_families(
        root, dataset_id=dataset_id, store_attrs=root_node.attrs or {}, scanned_utc=scanned_utc
    )
    scan.update(family_count=len(families), run_count=len(runs))
    return RunInventoryScan(dataset_id, scan, tuple(families), tuple(runs))


# --- writer ----------------------------------------------------------------------


def _rows_for(
    dataset_id: str, rows: Iterable[Mapping[str, Any]], columns: Sequence[str], what: str
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        unknown = set(row) - set(columns)
        if unknown:
            raise ValueError(f"{what} row has unknown columns: {sorted(unknown)}")
        payload = {column: row.get(column) for column in columns}
        if payload["dataset_id"] is None:
            payload["dataset_id"] = dataset_id
        if str(payload["dataset_id"]) != dataset_id:
            raise ValueError(
                f"{what} row is for dataset {payload['dataset_id']!r}, not {dataset_id!r}"
            )
        out.append(payload)
    return out


class RegistryRunInventoryMixin:
    def replace_dataset_run_inventory(
        self,
        dataset_id: str,
        scan: Mapping[str, Any],
        families: Iterable[Mapping[str, Any]],
        runs: Iterable[Mapping[str, Any]],
    ) -> None:
        """Make one dataset's rows in the three inventory tables equal to one scan.

        Deletes the dataset's rows in ``zarr_runs``, ``zarr_run_families`` and
        ``zarr_run_scans`` and inserts the given ones, in one transaction; a
        failure leaves the previous scan intact. Other datasets are untouched.
        Raises when migration 086 is not applied, when a row names another
        dataset or an unknown column, or when a run names a family not given.
        """

        missing = [
            table for table in RUN_INVENTORY_TABLES
            if not self._sqlite_object_exists(table, object_types=("table",))
        ]
        if missing:
            raise RuntimeError(
                f"Registry has no {', '.join(missing)} table(s); migration 086 is not applied."
            )
        dataset_id = str(dataset_id)
        (scan_row,) = _rows_for(dataset_id, [scan], SCAN_COLUMNS, "scan")
        family_rows = _rows_for(dataset_id, families, FAMILY_COLUMNS, "family")
        run_rows = _rows_for(dataset_id, runs, RUN_COLUMNS, "run")
        family_paths = {row["family_path"] for row in family_rows}
        orphans = sorted({row["family_path"] for row in run_rows} - family_paths)
        if orphans:
            raise ValueError(f"runs name families that are not given: {orphans}")
        with self._maybe_transaction():
            for table in (RUNS_TABLE, FAMILIES_TABLE, SCANS_TABLE):
                self.conn.execute(f"DELETE FROM {table} WHERE dataset_id = ?;", (dataset_id,))
            for table, columns, rows in (
                (SCANS_TABLE, SCAN_COLUMNS, [scan_row]),
                (FAMILIES_TABLE, FAMILY_COLUMNS, family_rows),
                (RUNS_TABLE, RUN_COLUMNS, run_rows),
            ):
                if rows:
                    self.conn.executemany(
                        f"INSERT INTO {table} ({', '.join(columns)}) "
                        f"VALUES ({', '.join(':' + column for column in columns)});",
                        rows,
                    )


@dataclass(frozen=True)
class ScanSummary:
    dataset_id: str
    zarr_path: str
    scan_status: str
    family_count: int
    run_count: int
    scanned_utc: str
    error: str | None


def _summary(result: RunInventoryScan) -> ScanSummary:
    scan = result.scan
    return ScanSummary(
        dataset_id=result.dataset_id,
        zarr_path=str(scan["zarr_path"]),
        scan_status=str(scan["scan_status"]),
        family_count=int(scan["family_count"]),
        run_count=int(scan["run_count"]),
        scanned_utc=str(scan["scanned_utc"]),
        error=scan["error"],
    )


def rescan_dataset(registry: "Registry", dataset_id: str) -> ScanSummary:
    """Scan one registered dataset's Zarr and replace its inventory rows.

    Looks up ``zarr_path`` in ``datasets`` (``LookupError`` when the dataset is
    not registered). Raises what the writer raises, for example when migration
    086 is not applied; a caller that must not fail (stage completion) catches.
    """

    row = registry.conn.execute(
        "SELECT zarr_path FROM datasets WHERE dataset_id = ?;", (str(dataset_id),)
    ).fetchone()
    if row is None:
        raise LookupError(f"dataset {dataset_id!r} is not registered")
    result = scan_dataset_run_inventory(row[0], dataset_id=str(dataset_id))
    registry.replace_dataset_run_inventory(
        result.dataset_id, result.scan, result.families, result.runs
    )
    return _summary(result)


# --- CLI ---------------------------------------------------------------------------


def _connect_read_only(registry_path: Path) -> sqlite3.Connection:
    if not Path(registry_path).is_file():
        raise FileNotFoundError(f"Registry not found: {registry_path}")
    conn = sqlite3.connect(f"file:{Path(registry_path)}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _select_datasets(conn: sqlite3.Connection, args: argparse.Namespace) -> tuple[list[tuple[str, str]], int]:
    """(dataset_id, zarr_path) pairs to scan, and how many --all skipped for a missing path."""

    if args.dataset:
        rows = conn.execute(
            "SELECT dataset_id, zarr_path FROM datasets WHERE dataset_id = ?;", (args.dataset,)
        ).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows], 0
    if args.recording:
        rows = conn.execute(
            "SELECT d.dataset_id, d.zarr_path FROM datasets d "
            "JOIN recordings r ON r.recording_id = d.recording_id "
            "WHERE (r.recording_name = ? OR r.recording_id = ?) AND d.zarr_use = 'analysis' "
            "ORDER BY d.dataset_id;",
            (args.recording, args.recording),
        ).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows], 0
    rows = conn.execute(
        "SELECT dataset_id, zarr_path FROM datasets "
        "WHERE zarr_use = 'analysis' AND status = 'active' ORDER BY dataset_id;"
    ).fetchall()
    selected = [(str(r[0]), str(r[1])) for r in rows if r[1] and Path(r[1]).is_dir()]
    return selected, len(rows) - len(selected)


def _stored_rows(
    conn: sqlite3.Connection, dataset_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    stored: dict[str, dict[str, Any]] = {
        dataset_id: {"scan": None, "families": {}, "runs": {}} for dataset_id in dataset_ids
    }
    wanted = set(dataset_ids)
    for row in conn.execute(f"SELECT {', '.join(SCAN_COLUMNS)} FROM {SCANS_TABLE};"):
        if row["dataset_id"] in wanted:
            stored[row["dataset_id"]]["scan"] = dict(row)
    for row in conn.execute(f"SELECT {', '.join(FAMILY_COLUMNS)} FROM {FAMILIES_TABLE};"):
        if row["dataset_id"] in wanted:
            stored[row["dataset_id"]]["families"][row["family_path"]] = dict(row)
    for row in conn.execute(f"SELECT {', '.join(RUN_COLUMNS)} FROM {RUNS_TABLE};"):
        if row["dataset_id"] in wanted:
            stored[row["dataset_id"]]["runs"][(row["family_path"], row["run_name"])] = dict(row)
    return stored


_IGNORED_IN_DIFF = frozenset({"scanned_utc", "scanner_version"})


def _diff(old: Mapping[Any, Mapping[str, Any]], new: Mapping[Any, Mapping[str, Any]]) -> dict[str, int]:
    changed = sum(
        1 for key in set(old) & set(new)
        if any(old[key].get(c) != new[key].get(c) for c in new[key] if c not in _IGNORED_IN_DIFF)
    )
    return {"added": len(set(new) - set(old)), "removed": len(set(old) - set(new)), "changed": changed}


def _dataset_report(result: RunInventoryScan, stored: Mapping[str, Any] | None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "dataset_id": result.dataset_id,
        "zarr_path": result.scan["zarr_path"],
        "scan_status": result.scan["scan_status"],
        "families": len(result.families),
        "runs": len(result.runs),
        "complete_runs": sum(row["counts_as_complete"] for row in result.runs),
        "error": result.scan["error"],
    }
    if stored is not None:
        new_families = {row["family_path"]: row for row in result.families}
        new_runs = {(row["family_path"], row["run_name"]): row for row in result.runs}
        report["previously_scanned_utc"] = (stored["scan"] or {}).get("scanned_utc")
        report["family_changes"] = _diff(stored["families"], new_families)
        report["run_changes"] = _diff(stored["runs"], new_runs)
        previous_status = (stored["scan"] or {}).get("scan_status")
        report["scan_status_changed"] = previous_status != result.scan["scan_status"]
    return report


def _changes_text(report: Mapping[str, Any]) -> str:
    if "family_changes" not in report:
        return "tables absent"
    if report["previously_scanned_utc"] is None:
        return "new"
    parts = []
    for label, key in (("families", "family_changes"), ("runs", "run_changes")):
        delta = report[key]
        if any(delta.values()):
            parts.append(f"{label} +{delta['added']} -{delta['removed']} ~{delta['changed']}")
    if report["scan_status_changed"]:
        parts.append("scan_status changed")
    return "; ".join(parts) or "unchanged"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fisheye.registry.run_inventory",
        description="Scan analysis Zarrs' run families into the registry run inventory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="Scan datasets; dry run unless --apply.")
    which = scan.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true",
                       help="Every active analysis dataset whose Zarr path exists.")
    which.add_argument("--recording", help="Analysis datasets of one recording (name or id).")
    which.add_argument("--dataset", help="One dataset id.")
    scan.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    scan.add_argument("--apply", action="store_true", help="Write the scan to the registry.")
    scan.add_argument("--json", action="store_true", help="Print the report as JSON.")
    scan.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                      help=f"Datasets scanned in parallel (default {DEFAULT_WORKERS}).")
    return parser


def run_scan(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """Run the ``scan`` command; return (exit code, report)."""

    from ..migrations import LATEST_MIGRATION_VERSION

    started = time.monotonic()
    conn = _connect_read_only(args.registry)
    try:
        schema_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
        tables_present = all(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?;", (table,)
            ).fetchone() is not None
            for table in RUN_INVENTORY_TABLES
        )
        selected, skipped_missing = _select_datasets(conn, args)
        stored = _stored_rows(conn, [d for d, _ in selected]) if tables_present else None
    finally:
        conn.close()

    report: dict[str, Any] = {
        "registry": str(args.registry),
        "registry_schema_version": schema_version,
        "code_latest_migration": LATEST_MIGRATION_VERSION,
        "tables_present": tables_present,
        "apply": bool(args.apply),
        "applied": False,
        "datasets_selected": len(selected),
        "datasets_skipped_path_missing": skipped_missing,
    }
    if not selected:
        report["error"] = "no dataset matched"
        return 2, report
    if args.apply and schema_version != LATEST_MIGRATION_VERSION:
        report["error"] = (
            f"Registry schema is {schema_version}, this code's latest migration is "
            f"{LATEST_MIGRATION_VERSION}. Refusing: opening it to write would migrate it, or the "
            "code is older than the registry. Bring the registry and the code to the same "
            "version first."
        )
        return 1, report

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        results = list(
            pool.map(lambda item: scan_dataset_run_inventory(item[1], dataset_id=item[0]), selected)
        )
    scan_seconds = time.monotonic() - started

    datasets = [
        _dataset_report(result, None if stored is None else stored[result.dataset_id])
        for result in results
    ]
    report["datasets"] = datasets
    report["totals"] = {
        "families": sum(item["families"] for item in datasets),
        "runs": sum(item["runs"] for item in datasets),
        "complete_runs": sum(item["complete_runs"] for item in datasets),
        "scan_status": dict(Counter(item["scan_status"] for item in datasets)),
    }
    report["scan_seconds"] = round(scan_seconds, 3)

    if args.apply:
        from ..db import Registry

        registry = Registry(Path(args.registry))
        try:
            for result in results:
                registry.replace_dataset_run_inventory(
                    result.dataset_id, result.scan, result.families, result.runs
                )
        except (RuntimeError, ValueError, sqlite3.DatabaseError) as exc:
            report["error"] = f"write failed: {type(exc).__name__}: {exc}"
            return 1, report
        finally:
            registry.close()
        report["applied"] = True
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return 0, report


def _print_report(report: Mapping[str, Any]) -> None:
    print(f"registry: {report['registry']} (schema {report['registry_schema_version']}, "
          f"code latest {report['code_latest_migration']}; inventory tables "
          f"{'present' if report['tables_present'] else 'absent'})")
    for item in report.get("datasets", []):
        line = (f"  {item['dataset_id']}  {item['scan_status']:<15} families {item['families']:>3}"
                f"  runs {item['runs']:>4}  {_changes_text(item)}")
        if item["error"]:
            line += f"  ({item['error']})"
        print(line)
    totals = report.get("totals")
    if totals:
        print(f"datasets {report['datasets_selected']} (skipped, path missing: "
              f"{report['datasets_skipped_path_missing']}); families {totals['families']}; "
              f"runs {totals['runs']} ({totals['complete_runs']} complete); scan_status "
              + ", ".join(f"{k} {v}" for k, v in sorted(totals["scan_status"].items()))
              + f"; scan {report['scan_seconds']} s")
    if report.get("error"):
        print(f"refused: {report['error']}" if report["apply"] else report["error"], file=sys.stderr)
    elif report["apply"]:
        print("applied" if report["applied"] else "not applied")
    else:
        print("dry run: nothing written (use --apply to write)")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code, report = run_scan(args)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        _print_report(report)
    return code


__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "FAMILIES_TABLE",
    "FAMILIES_TABLE_SQL",
    "FAMILY_COLUMNS",
    "FAMILY_STAGE_MAP",
    "RUNS_TABLE",
    "RUNS_TABLE_SQL",
    "RUN_ATTRS_ALLOWLIST",
    "RUN_COLUMNS",
    "RUN_INVENTORY_INDEX_SQL",
    "RUN_INVENTORY_TABLES",
    "RUN_INVENTORY_TABLE_SQL",
    "RUN_SCOPE_NAMES",
    "RegistryRunInventoryMixin",
    "RunInventoryScan",
    "SCANS_TABLE",
    "SCANS_TABLE_SQL",
    "SCAN_COLUMNS",
    "SCAN_STATUSES",
    "SCAN_STATUS_ERROR",
    "SCAN_STATUS_OK",
    "SCAN_STATUS_ROOT_UNREADABLE",
    "SCAN_STATUS_ZARR_MISSING",
    "SELECTED_BY_VALUES",
    "ScanSummary",
    "UNMARKED_COMPLETION_STATUS",
    "UNREADABLE_COMPLETION_STATUS",
    "main",
    "rescan_dataset",
    "scan_dataset_run_inventory",
    "scanner_version",
    "stage_id_for_family",
]
