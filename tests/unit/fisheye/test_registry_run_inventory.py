"""Migration 086: the run inventory (``zarr_run_scans``, ``zarr_run_families``, ``zarr_runs``).

Fake analysis Zarrs are plain directories of ``zarr.json`` files; the scanner
reads nothing else, so no Zarr library is needed.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from fisheye.registry import run_inventory
from fisheye.registry.db import Registry
from fisheye.registry.migrations import (
    ADDITIVE_MIGRATIONS,
    LATEST_MIGRATION_VERSION,
    MIGRATION_METHODS,
)
from fisheye.registry.run_inventory import (
    RUN_INVENTORY_TABLES,
    rescan_dataset,
    scan_dataset_run_inventory,
    stage_id_for_family,
)
from fisheye.shared.zarr_run_completion import (
    COMPLETION_EPOCH_ATTR,
    PALETTE_STORE_EPOCH_ATTR,
    RUN_COMPLETION_CONTRACT,
    RUN_COMPLETION_CONTRACT_ATTR,
    RUN_COMPLETION_STATUS_ATTR,
    is_run_complete_in_parent_attrs,
)

from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template

T0 = "2026-12-13T00:00:00+00:00"


# --- fake zarr trees ---------------------------------------------------------------


def _node(directory: Path, attrs: dict[str, Any] | None = None, node_type: str = "group") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"zarr_format": 3, "node_type": node_type, "attributes": attrs or {}}
    if node_type == "array":
        payload.update(shape=[4], data_type="uint8")
    (directory / "zarr.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def _marked(status: str, **extra: Any) -> dict[str, Any]:
    return {
        RUN_COMPLETION_CONTRACT_ATTR: RUN_COMPLETION_CONTRACT,
        RUN_COMPLETION_STATUS_ATTR: status,
        **extra,
    }


def _zarr(root: Path, families: dict[str, tuple[dict[str, Any], dict[str, dict[str, Any]]]],
          root_attrs: dict[str, Any] | None = None) -> Path:
    _node(root, root_attrs or {})
    for family_path, (parent_attrs, runs) in families.items():
        parts = family_path.split("/")
        for depth in range(1, len(parts)):
            intermediate = root.joinpath(*parts[:depth])
            if not (intermediate / "zarr.json").exists():
                _node(intermediate)
        family_dir = _node(root / family_path, parent_attrs)
        for run_name, run_attrs in runs.items():
            _node(family_dir / run_name, run_attrs)
    return root


def _scan(root: Path, dataset_id: str = "ds1") -> run_inventory.RunInventoryScan:
    return scan_dataset_run_inventory(root, dataset_id=dataset_id, scanned_utc=T0, version="test")


def _families(result) -> dict[str, dict[str, Any]]:
    return {row["family_path"]: row for row in result.families}


def _runs(result) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["family_path"], row["run_name"]): row for row in result.runs}


RUN_VARIANTS = {
    "r1_unmarked": {},
    "r2_complete": _marked("complete"),
    "r3_running": _marked("running"),
    "r4_failed": _marked("failed"),
}


# --- registry seeding -------------------------------------------------------------


def _register(registry: Registry, dataset_id: str, recording: str, zarr_path: Path,
              *, status: str = "active", zarr_use: str = "analysis") -> None:
    registry.upsert_recording(
        recording_id=recording, session_uuid=f"session-{recording}", recording_name=recording,
        recording_type="behavior", recording_path=f"/rec/{recording}",
    )
    registry.upsert_dataset(
        dataset_id, session_uuid=f"session-{recording}",
        zarr_path=Path(f"/rec/{recording}/zarr/{dataset_id}.zarr"), recording_id=recording,
        artifact_kind="source_recording", zarr_origin="source", zarr_use=zarr_use,
    )
    registry.conn.execute(
        "UPDATE datasets SET zarr_path = ?, status = ? WHERE dataset_id = ?;",
        (str(zarr_path), status, dataset_id),
    )
    registry.conn.commit()


def _table_rows(registry_or_conn, table: str, dataset_id: str | None = None) -> list[dict]:
    conn = registry_or_conn.conn if isinstance(registry_or_conn, Registry) else registry_or_conn
    conn.row_factory = sqlite3.Row
    sql = f"SELECT * FROM {table}"
    params: tuple = ()
    if dataset_id is not None:
        sql += " WHERE dataset_id = ?"
        params = (dataset_id,)
    return [dict(row) for row in conn.execute(sql + " ORDER BY 1, 2;", params)]


def _two_dataset_registry(tmp_path: Path) -> tuple[Path, Path, Path]:
    path = tmp_path / "r.sqlite"
    zarr_a = _zarr(tmp_path / "a.zarr", {
        "detect_runs": ({COMPLETION_EPOCH_ATTR: 2, "latest_complete": "d1"},
                        {"d1": _marked("complete"), "d2": _marked("complete")}),
        "analysis/swim_bout_runs": ({}, {"sb1": {"detection_method": "peak_event", "fps": 100.0}}),
    })
    zarr_b = _zarr(tmp_path / "b.zarr", {"tracking_runs": ({}, {"t1": {}})})
    registry = registry_from_empty_template(path)
    try:
        _register(registry, "dsA", "recA", zarr_a)
        _register(registry, "dsB", "recB", zarr_b)
    finally:
        registry.close()
    return path, zarr_a, zarr_b


# --- completion parity ------------------------------------------------------------


@pytest.mark.parametrize(
    ("parent_attrs", "expected"),
    [
        ({}, {"r1_unmarked": 1, "r2_complete": 1, "r3_running": 0, "r4_failed": 0}),
        ({COMPLETION_EPOCH_ATTR: 1}, {"r1_unmarked": 0, "r2_complete": 1, "r3_running": 0, "r4_failed": 0}),
        ({COMPLETION_EPOCH_ATTR: 2}, {"r1_unmarked": 0, "r2_complete": 1, "r3_running": 0, "r4_failed": 0}),
        ({COMPLETION_EPOCH_ATTR: 0}, {"r1_unmarked": 1, "r2_complete": 1, "r3_running": 0, "r4_failed": 0}),
    ],
    ids=["legacy_unstamped", "epoch1", "epoch2", "epoch0"],
)
def test_completion_matches_the_owner_module(tmp_path: Path, parent_attrs, expected) -> None:
    root = _zarr(tmp_path / "z.zarr", {"detect_runs": (parent_attrs, RUN_VARIANTS)})
    runs = _runs(_scan(root))
    got = {name: runs[("detect_runs", name)]["counts_as_complete"] for name in RUN_VARIANTS}
    assert got == expected
    owner = {
        name: int(is_run_complete_in_parent_attrs(parent_attrs, attrs, record_legacy_acceptance=False))
        for name, attrs in RUN_VARIANTS.items()
    }
    assert got == owner
    statuses = {name: runs[("detect_runs", name)]["completion_status"] for name in RUN_VARIANTS}
    assert statuses == {"r1_unmarked": "unmarked", "r2_complete": "complete",
                        "r3_running": "running", "r4_failed": "failed"}
    family = _families(_scan(root))["detect_runs"]
    assert family["run_count"] == 4
    assert family["complete_run_count"] == sum(expected.values())
    assert family["completion_epoch"] == parent_attrs.get(COMPLETION_EPOCH_ATTR)


def test_post_cutover_store_refuses_legacy_default_without_raising(tmp_path: Path) -> None:
    # The owner raises MissingCompletionEpochError for an unstamped parent in a
    # fail-closed store; the scanner records the unmarked run as not complete.
    root = _zarr(
        tmp_path / "z.zarr",
        {"detect_runs": ({}, {"a": {}, "b": _marked("complete")})},
        root_attrs={PALETTE_STORE_EPOCH_ATTR: 1},
    )
    result = _scan(root)
    assert result.scan["scan_status"] == "ok"
    runs = _runs(result)
    assert runs[("detect_runs", "a")]["counts_as_complete"] == 0
    assert runs[("detect_runs", "b")]["counts_as_complete"] == 1


def test_unreadable_run_metadata_is_listed_and_never_complete(tmp_path: Path) -> None:
    root = _zarr(tmp_path / "z.zarr", {"detect_runs": ({}, {"good": {}})})
    (root / "detect_runs" / "bad").mkdir()
    (root / "detect_runs" / "bad" / "zarr.json").write_text("{not json", encoding="utf-8")
    (root / "detect_runs" / "no_metadata_dir").mkdir()  # not a Zarr node: ignored
    _node(root / "detect_runs" / "an_array", node_type="array")  # not a run
    runs = _runs(_scan(root))
    assert set(runs) == {("detect_runs", "good"), ("detect_runs", "bad")}
    assert runs[("detect_runs", "bad")]["completion_status"] == "unreadable"
    assert runs[("detect_runs", "bad")]["counts_as_complete"] == 0


# --- selector ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("attrs", "selected", "selected_by"),
    [
        ({"authoritative_run": "a", "latest_complete": "b", "latest": "c"}, "a", "authoritative_run"),
        ({"latest_complete": "b", "latest": "c"}, "b", "latest_complete"),
        ({"latest": "c"}, "c", "latest"),
        ({"authoritative_run": "  ", "latest": "c"}, "c", "latest"),
        ({}, None, None),
        ({"latest_pending": "c"}, None, None),
    ],
)
def test_selector_precedence_and_no_sorted_fallback(tmp_path: Path, attrs, selected, selected_by) -> None:
    runs = {name: _marked("complete") for name in ("a", "b", "c")}
    root = _zarr(tmp_path / "z.zarr", {"detect_runs": (attrs, runs)})
    result = _scan(root)
    family = _families(result)["detect_runs"]
    assert (family["selected_run"], family["selected_by"]) == (selected, selected_by)
    flags = {row["run_name"]: row["is_selected"] for row in result.runs}
    assert flags == {name: int(name == selected) for name in runs}
    assert family["latest_pending"] == attrs.get("latest_pending")


def test_selector_naming_a_missing_run_is_kept_verbatim(tmp_path: Path) -> None:
    root = _zarr(tmp_path / "z.zarr", {"detect_runs": ({"latest": "gone"}, {"a": {}})})
    result = _scan(root)
    assert _families(result)["detect_runs"]["selected_run"] == "gone"
    assert [row["is_selected"] for row in result.runs] == [0]


# --- families and stages ------------------------------------------------------------


def test_stage_mapping_from_the_catalog(tmp_path: Path) -> None:
    root = _zarr(tmp_path / "z.zarr", {
        "detect_runs": ({}, {"d": {}}),
        "tracking_runs": ({}, {"t": {}}),
        "subject_mask_bundle_runs": ({}, {"m": {}}),
        "analysis/swim_bout_runs": ({}, {"s": {}}),
        "analysis/body_frame_runs": ({}, {"b": {}}),
        "analysis/chaser_relative_frame_runs": ({}, {"c": {}}),
    })
    stages = {path: row["stage_id"] for path, row in _families(_scan(root)).items()}
    assert stages == {
        "detect_runs": "detect",
        "tracking_runs": "tracks",
        "subject_mask_bundle_runs": None,
        "analysis/swim_bout_runs": "swim_bouts",
        "analysis/body_frame_runs": None,
        "analysis/chaser_relative_frame_runs": None,
    }
    assert stage_id_for_family("analysis/track_kinematics_runs/provider") == "track_kinematics"
    assert stage_id_for_family("analysis/unknown_runs") is None


def test_non_runs_catalog_families_and_scoped_runs(tmp_path: Path) -> None:
    root = _zarr(tmp_path / "z.zarr", {
        "analysis/arena_geometry_selection": (
            {COMPLETION_EPOCH_ATTR: 2, "latest_complete": "sel1"}, {"sel1": _marked("complete")},
        ),
        "analysis/calibration": ({}, {"not_a_family": {}}),
        "analysis/track_kinematics_runs/provider": (
            {COMPLETION_EPOCH_ATTR: 2, "latest_complete": "p1"},
            {"p1": _marked("complete"), "p2": _marked("running")},
        ),
    })
    _node(root / "raw_video")
    _node(root / "raw_video" / "images_ds", node_type="array")
    _node(root / "notes_dir")  # neither *_runs nor in the catalog
    result = _scan(root)
    families = _families(result)
    assert set(families) == {
        "analysis/arena_geometry_selection",
        "analysis/track_kinematics_runs/provider",
        "raw_video/images_ds",
    }
    assert families["analysis/arena_geometry_selection"]["stage_id"] == "arena_geometry_selection"
    assert families["analysis/arena_geometry_selection"]["selected_run"] == "sel1"
    assert families["raw_video/images_ds"]["stage_id"] == "downsample"
    assert families["raw_video/images_ds"]["run_count"] == 0
    provider = families["analysis/track_kinematics_runs/provider"]
    assert provider["stage_id"] == "track_kinematics"
    assert (provider["run_count"], provider["complete_run_count"], provider["completion_epoch"]) == (2, 1, 2)
    assert set(_runs(result)) == {
        ("analysis/arena_geometry_selection", "sel1"),
        ("analysis/track_kinematics_runs/provider", "p1"),
        ("analysis/track_kinematics_runs/provider", "p2"),
    }
    assert result.scan["family_count"] == 3
    assert result.scan["run_count"] == 3


def test_a_marked_run_named_like_a_scope_stays_a_run(tmp_path: Path) -> None:
    root = _zarr(tmp_path / "z.zarr", {"analysis/swim_bout_runs": ({}, {"offline": _marked("complete")})})
    _node(root / "analysis" / "swim_bout_runs" / "offline" / "bouts")
    result = _scan(root)
    assert set(_families(result)) == {"analysis/swim_bout_runs"}
    assert set(_runs(result)) == {("analysis/swim_bout_runs", "offline")}


def test_run_columns_and_attrs_allowlist(tmp_path: Path) -> None:
    root = _zarr(tmp_path / "z.zarr", {
        "analysis/swim_bout_runs": ({}, {"sb": _marked(
            "complete", detection_method="peak_event", exponential_tau_s=0.025, fps=100.0,
            default_signal_id=4, method="ignored", stage_selector_eligible=False,
            palette_run_started_at_utc="2026-12-03T14:57:57Z",
            palette_run_completed_at_utc="2026-12-03T14:58:05Z",
        )}),
        "analysis/body_frame_runs": ({}, {"bf": {
            "heading_recipe": {"recipe_id": "x", "nan": float("nan")}, "keypoint_authority": False,
            "production_candidate": True, "stage_selector_eligible": "yes",
        }}),
        "detect_runs": ({}, {"d": {"detection_method": "not allowlisted here"}}),
    })
    runs = _runs(_scan(root))
    sb = runs[("analysis/swim_bout_runs", "sb")]
    assert json.loads(sb["attrs_json"]) == {
        "default_signal_id": 4, "detection_method": "peak_event", "exponential_tau_s": 0.025, "fps": 100.0,
    }
    assert (sb["started_utc"], sb["completed_utc"]) == ("2026-12-03T14:57:57Z", "2026-12-03T14:58:05Z")
    assert (sb["stage_selector_eligible"], sb["production_candidate"]) == (0, None)
    bf = runs[("analysis/body_frame_runs", "bf")]
    assert json.loads(bf["attrs_json"]) == {
        "heading_recipe": {"nan": None, "recipe_id": "x"}, "keypoint_authority": False,
    }
    assert (bf["stage_selector_eligible"], bf["production_candidate"]) == ('"yes"', 1)
    assert runs[("detect_runs", "d")]["attrs_json"] is None


# --- failure cases ------------------------------------------------------------------


def test_missing_zarr_and_unreadable_root_give_scan_rows(tmp_path: Path) -> None:
    missing = _scan(tmp_path / "nope.zarr")
    assert missing.scan["scan_status"] == "zarr_missing"
    assert "does not exist" in missing.scan["error"]
    assert (missing.families, missing.runs) == ((), ())

    (tmp_path / "bad.zarr").mkdir()
    (tmp_path / "bad.zarr" / "zarr.json").write_text("{", encoding="utf-8")
    _node(tmp_path / "bad.zarr" / "detect_runs")
    bad = _scan(tmp_path / "bad.zarr")
    assert bad.scan["scan_status"] == "root_unreadable"
    assert bad.scan["error"]
    assert (bad.families, bad.runs) == ((), ())

    (tmp_path / "empty.zarr").mkdir()
    assert _scan(tmp_path / "empty.zarr").scan["scan_status"] == "root_unreadable"

    _node(tmp_path / "array.zarr", node_type="array")
    assert _scan(tmp_path / "array.zarr").scan["scan_status"] == "root_unreadable"

    path = tmp_path / "r.sqlite"
    registry = registry_from_empty_template(path)
    try:
        _register(registry, "dsM", "recM", tmp_path / "nope.zarr")
        summary = rescan_dataset(registry, "dsM")
        assert (summary.scan_status, summary.family_count, summary.run_count) == ("zarr_missing", 0, 0)
        assert _table_rows(registry, "zarr_run_scans")[0]["scan_status"] == "zarr_missing"
        with pytest.raises(LookupError):
            rescan_dataset(registry, "not-registered")
    finally:
        registry.close()


def _snapshot(root: Path) -> dict[str, tuple]:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath) / name
            stat = path.stat()
            out[str(path)] = (stat.st_mtime_ns, stat.st_size, path.read_bytes() if path.is_file() else None)
        out[dirpath] = (Path(dirpath).stat().st_mtime_ns, tuple(sorted(os.listdir(dirpath))))
    return out


def test_scanner_is_read_only(tmp_path: Path) -> None:
    root = _zarr(tmp_path / "z.zarr", {
        "detect_runs": ({COMPLETION_EPOCH_ATTR: 2, "latest_complete": "a"},
                        {"a": _marked("complete"), "b": {}}),
        "analysis/track_kinematics_runs/provider": ({}, {"p": _marked("complete")}),
        "analysis/arena_geometry_selection": ({}, {"s": {}}),
    })
    before = _snapshot(tmp_path)
    _scan(root)
    _scan(tmp_path / "absent.zarr")
    assert _snapshot(tmp_path) == before


# --- writer -------------------------------------------------------------------------


def test_whole_dataset_replace_drops_vanished_runs_and_keeps_other_datasets(tmp_path: Path) -> None:
    path, zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    registry = Registry(path)
    try:
        assert rescan_dataset(registry, "dsA").run_count == 3
        assert rescan_dataset(registry, "dsB").run_count == 1
        before_b = {table: _table_rows(registry, table, "dsB") for table in RUN_INVENTORY_TABLES}

        for child in (zarr_a / "detect_runs" / "d2").iterdir():
            child.unlink()
        (zarr_a / "detect_runs" / "d2").rmdir()
        summary = rescan_dataset(registry, "dsA")
        assert (summary.scan_status, summary.family_count, summary.run_count) == ("ok", 2, 2)

        runs_a = {(row["family_path"], row["run_name"]) for row in _table_rows(registry, "zarr_runs", "dsA")}
        assert runs_a == {("detect_runs", "d1"), ("analysis/swim_bout_runs", "sb1")}
        family = next(row for row in _table_rows(registry, "zarr_run_families", "dsA")
                      if row["family_path"] == "detect_runs")
        assert (family["run_count"], family["selected_run"], family["selected_by"]) == (1, "d1", "latest_complete")
        assert {table: _table_rows(registry, table, "dsB") for table in RUN_INVENTORY_TABLES} == before_b
        scans = {row["dataset_id"]: row for row in _table_rows(registry, "zarr_run_scans")}
        assert set(scans) == {"dsA", "dsB"}
        assert scans["dsA"]["scanner_version"]
    finally:
        registry.close()


def test_failed_replace_keeps_the_previous_scan(tmp_path: Path) -> None:
    path, _zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    registry = Registry(path)
    try:
        rescan_dataset(registry, "dsA")
        before = {table: _table_rows(registry, table) for table in RUN_INVENTORY_TABLES}
        result = scan_dataset_run_inventory(_zarr_a, dataset_id="dsA")
        bad_runs = [dict(result.runs[0], counts_as_complete=7)]
        with pytest.raises(sqlite3.IntegrityError):
            registry.replace_dataset_run_inventory("dsA", result.scan, result.families, bad_runs)
        assert {table: _table_rows(registry, table) for table in RUN_INVENTORY_TABLES} == before
        with pytest.raises(ValueError, match="not 'dsA'"):
            registry.replace_dataset_run_inventory("dsA", dict(result.scan, dataset_id="dsB"), (), ())
        with pytest.raises(ValueError, match="unknown columns"):
            registry.replace_dataset_run_inventory("dsA", dict(result.scan, colour="red"), (), ())
        with pytest.raises(ValueError, match="not given"):
            registry.replace_dataset_run_inventory("dsA", result.scan, (), result.runs)
        assert {table: _table_rows(registry, table) for table in RUN_INVENTORY_TABLES} == before
    finally:
        registry.close()


def test_replace_refuses_without_migration_086(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "r.sqlite")
    try:
        registry.conn.execute("DROP TABLE zarr_runs;")
        registry.conn.commit()
        with pytest.raises(RuntimeError, match="migration 086"):
            registry.replace_dataset_run_inventory("ds", {"dataset_id": "ds"}, (), ())
    finally:
        registry.close()


# --- migration ----------------------------------------------------------------------


def test_migration_086_is_additive_and_creates_the_tables(tmp_path: Path) -> None:
    assert (86, "run_inventory", "_migration_086_run_inventory") in MIGRATION_METHODS
    assert 86 in ADDITIVE_MIGRATIONS
    assert LATEST_MIGRATION_VERSION >= 86
    registry = registry_from_empty_template(tmp_path / "r.sqlite")
    try:
        kinds = dict(registry.conn.execute(
            "SELECT name, type FROM sqlite_master WHERE name IN (?, ?, ?);", RUN_INVENTORY_TABLES
        ).fetchall())
        assert kinds == {table: "table" for table in RUN_INVENTORY_TABLES}
        for table in RUN_INVENTORY_TABLES:
            assert registry.conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0] == 0
        assert registry.conn.execute(
            "SELECT additive FROM schema_version WHERE version = 86;").fetchone()[0] == 1
    finally:
        registry.close()


def test_migration_086_upgrades_an_085_registry_without_touching_rows(tmp_path: Path) -> None:
    path, _zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    registry = Registry(path)
    counted = ("recordings", "datasets", "provenance", "recording_step_status")
    before = {table: registry.conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
              for table in counted}
    for table in RUN_INVENTORY_TABLES:
        registry.conn.execute(f"DROP TABLE {table};")
    # Rewind every migration after 85, so the reopen has them all to apply.
    registry.conn.execute("DELETE FROM schema_version WHERE version >= 86;")
    registry.conn.execute("PRAGMA user_version = 85;")
    registry.conn.commit()
    registry.close()

    registry = Registry(path)
    try:
        assert registry.conn.execute("PRAGMA user_version;").fetchone()[0] == LATEST_MIGRATION_VERSION
        after = {table: registry.conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
                 for table in counted}
        assert after == before
        assert rescan_dataset(registry, "dsA").run_count == 3
        assert registry.conn.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        registry.close()


def test_deleting_a_dataset_cascades_its_inventory(tmp_path: Path) -> None:
    path, _zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    registry = Registry(path)
    try:
        rescan_dataset(registry, "dsA")
        rescan_dataset(registry, "dsB")
        registry.conn.execute("DELETE FROM datasets WHERE dataset_id = 'dsA';")
        for table in RUN_INVENTORY_TABLES:
            assert {row["dataset_id"] for row in _table_rows(registry, table)} == {"dsB"}
    finally:
        registry.close()


# --- CLI ----------------------------------------------------------------------------


def test_cli_dry_run_does_not_change_the_registry(tmp_path: Path, capsys) -> None:
    path, _zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    before = path.read_bytes()
    assert run_inventory.main(["scan", "--all", "--registry", str(path)]) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and "new" in out
    assert path.read_bytes() == before

    assert run_inventory.main(["scan", "--all", "--registry", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["datasets_selected"] == 2
    assert report["totals"]["runs"] == 4
    assert report["totals"]["scan_status"] == {"ok": 2}
    assert report["applied"] is False
    assert path.read_bytes() == before


def test_cli_apply_then_dry_run_reports_changes(tmp_path: Path, capsys) -> None:
    path, zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    assert run_inventory.main(["scan", "--all", "--registry", str(path), "--apply"]) == 0
    capsys.readouterr()
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM zarr_runs;").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(*) FROM zarr_run_scans;").fetchone()[0] == 2
    finally:
        conn.close()

    assert run_inventory.main(["scan", "--dataset", "dsA", "--registry", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["datasets"][0]["run_changes"] == {"added": 0, "removed": 0, "changed": 0}

    _node(zarr_a / "detect_runs" / "d3", _marked("running"))
    _node(zarr_a / "analysis" / "swim_bout_runs" / "sb1", {"detection_method": "threshold"})
    assert run_inventory.main(["scan", "--recording", "recA", "--registry", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [item["dataset_id"] for item in report["datasets"]] == ["dsA"]
    assert report["datasets"][0]["run_changes"] == {"added": 1, "removed": 0, "changed": 1}
    assert report["datasets"][0]["family_changes"]["changed"] == 1  # detect_runs run_count


def test_cli_reports_tables_absent(tmp_path: Path, capsys) -> None:
    path, _zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE zarr_runs;")
    conn.commit()
    conn.close()
    assert run_inventory.main(["scan", "--all", "--registry", str(path)]) == 0
    assert "tables absent" in capsys.readouterr().out


def test_cli_apply_refuses_schema_mismatch_without_migrating(tmp_path: Path, capsys) -> None:
    path, _zarr_a, _zarr_b = _two_dataset_registry(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {LATEST_MIGRATION_VERSION - 1};")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    assert run_inventory.main(["scan", "--all", "--registry", str(path), "--apply"]) == 1
    assert "refused" in capsys.readouterr().err
    assert path.read_bytes() == before
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version;").fetchone()[0] == LATEST_MIGRATION_VERSION - 1
        assert conn.execute("SELECT COUNT(*) FROM zarr_run_scans;").fetchone()[0] == 0
    finally:
        conn.close()


def test_cli_selection_and_exit_codes(tmp_path: Path, capsys) -> None:
    path, _zarr_a, zarr_b = _two_dataset_registry(tmp_path)
    registry = Registry(path)
    try:
        _register(registry, "dsGone", "recGone", tmp_path / "gone.zarr")
        _register(registry, "dsInactive", "recIn", zarr_b, status="missing")
        _register(registry, "dsTrain", "recT", zarr_b, zarr_use="training")
    finally:
        registry.close()
    assert run_inventory.main(["scan", "--all", "--registry", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [item["dataset_id"] for item in report["datasets"]] == ["dsA", "dsB"]
    assert report["datasets_skipped_path_missing"] == 1

    assert run_inventory.main(["scan", "--dataset", "dsGone", "--registry", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["datasets"][0]["scan_status"] == "zarr_missing"

    assert run_inventory.main(["scan", "--dataset", "nope", "--registry", str(path)]) == 2
    assert run_inventory.main(["scan", "--recording", "nope", "--registry", str(path)]) == 2
    assert run_inventory.main(["scan", "--recording", "recT", "--registry", str(path)]) == 2
    assert run_inventory.main(["scan", "--all", "--registry", str(tmp_path / "absent.sqlite")]) == 2
    with pytest.raises(SystemExit):
        run_inventory.main(["scan", "--registry", str(path)])
    with pytest.raises(SystemExit):
        run_inventory.main(["scan", "--all", "--dataset", "dsA", "--registry", str(path)])
    capsys.readouterr()
