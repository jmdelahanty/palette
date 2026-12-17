"""dish_design of unified recordings, from Orange's recording geometry contract."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from fisheye.shared import recording_dish_design as dish_design_module
from fisheye.registry.db import Registry
from fisheye.registry.migrations import ADDITIVE_MIGRATIONS, LATEST_MIGRATION_VERSION
from fisheye.shared.recording_dish_design import (
    GEOMETRY_CONTRACT_RELATIVE,
    recording_dish_design,
    recording_dish_design_and_correction,
    recording_dish_design_correction,
    recording_dish_design_fields,
)
from fisheye.shared.recording_geometry import RecordingGeometryError

from tests.unit.fisheye import test_current_clipped_recording_import as clipped


def _camera(design: str | None = "palm1", *, rim: str | None = None) -> dict:
    rim = design if rim is None else rim
    camera: dict = {
        "daily_registration_geometry": {
            "recording_snapshot_entry": {
                "accepted_inner_rim_boundary": {"physical_geometry": {"dish_design_id": rim}},
                "accepted_experimental_area_boundary": {"physical_geometry": {"dish_design_id": rim}},
            }
        }
    }
    if design is not None:
        camera["tank_design"] = {
            "owner": "selected_canvas", "status": "referenced", "tank_design_id": design,
        }
    return camera


def _write(recording: Path, cameras: dict, *, version: int = 2) -> None:
    path = recording / GEOMETRY_CONTRACT_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_id": "orange.recording.geometry_contract",
        "schema_version": version,
        "cameras": cameras,
    }))


@pytest.mark.parametrize("version", [1, 2, 3])
def test_each_camera_reads_its_own_design(tmp_path: Path, version: int) -> None:
    _write(tmp_path, {"2010093": _camera("palm1"), "2010095": _camera("palm2")}, version=version)

    assert recording_dish_design(tmp_path, "2010093") == "palm1"
    assert recording_dish_design(tmp_path, "2010095") == "palm2"
    assert recording_dish_design(tmp_path, "2010093", declared="palm1") == "palm1"


def test_absent_sources_keep_the_declared_value(tmp_path: Path) -> None:
    assert recording_dish_design(tmp_path, "2010093") is None
    assert recording_dish_design(tmp_path, "2010093", declared="legacy") == "legacy"
    assert recording_dish_design(None, "2010093", declared="legacy") == "legacy"
    _write(tmp_path, {"2010093": {}, "2010094": _camera(None, rim=None)})
    assert recording_dish_design(tmp_path, "2010093") is None
    assert recording_dish_design(tmp_path, "2010096") is None
    camera = _camera(None)
    camera["daily_registration_geometry"] = {}
    _write(tmp_path, {"2010093": camera})
    assert recording_dish_design(tmp_path, "2010093") is None


@pytest.mark.parametrize(
    ("cameras", "version", "declared", "match"),
    [
        ({"2010093": _camera("palm1")}, 4, None, "version"),
        ({"2010093": _camera("palm1", rim="palm2")}, 2, None, "disagrees with tank_design_id"),
        ({"2010093": _camera(None, rim="palm1")}, 2, None, "no tank_design"),
        ({"2010093": {**_camera("palm1"), "tank_design": {"status": "missing"}}}, 2, None, "referenced"),
        ({"2010093": {**_camera("palm1"), "tank_design": {"status": "referenced", "tank_design_id": ""}}},
         2, None, "referenced"),
        ({"2010093": _camera("palm1")}, 2, "palm2", "disagrees with"),
    ],
)
def test_contradictions_are_refused(tmp_path: Path, cameras, version, declared, match) -> None:
    _write(tmp_path, cameras, version=version)

    with pytest.raises(RecordingGeometryError, match=match):
        recording_dish_design(tmp_path, "2010093", declared=declared)


def test_unparseable_contract_is_refused(tmp_path: Path) -> None:
    path = tmp_path / GEOMETRY_CONTRACT_RELATIVE
    path.parent.mkdir(parents=True)
    path.write_text("{")

    with pytest.raises(RecordingGeometryError, match="not JSON"):
        recording_dish_design(tmp_path, "2010093")


def test_current_source_import_projects_dish_design_to_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = clipped._write_current_clipped_recording

    def with_contract(*args, **kwargs):
        recording = original(*args, **kwargs)
        _write(recording, {clipped.CAMERA: _camera("palm2")})
        return recording

    monkeypatch.setattr(clipped, "_write_current_clipped_recording", with_contract)
    registry = clipped._registered_crop_collection(tmp_path, monkeypatch)
    try:
        rows = registry.conn.execute(
            "SELECT dish_design, dish_design_correction_id FROM recordings;"
        ).fetchall()
    finally:
        registry.close()

    assert [tuple(row) for row in rows] == [("palm2", None)]


# --- Recorded label corrections (palette.recording_dish_design_correction v1) --

_INNER = "daily_registration_geometry.recording_snapshot_entry.accepted_inner_rim_boundary.physical_geometry.dish_design_id"
_AREA = "daily_registration_geometry.recording_snapshot_entry.accepted_experimental_area_boundary.physical_geometry.dish_design_id"


def _contract_sha(recording: Path) -> str:
    return hashlib.sha256((recording / GEOMETRY_CONTRACT_RELATIVE).read_bytes()).hexdigest()


def _record(camera: str, sha: str, **overrides) -> dict:
    record = {
        "correction_id": f"fix_{camera}",
        "recording_session": "2026_12_07_13_03_51",
        "camera_serial": camera,
        "geometry_contract_sha256": sha,
        "stale_dish_design_id": "palm1",
        "dish_design_id": "palm2",
        "stale_label_paths": [f"cameras.{camera}.{_INNER}", f"cameras.{camera}.{_AREA}"],
        "evidence": "rims accepted before the canvas save",
        "approved_by": "Jeremy Delahanty",
        "approved_on": "2026-12-07",
    }
    record.update(overrides)
    return record


def _use(monkeypatch, tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "corrections.json"
    path.write_text(json.dumps({
        "schema_id": "palette.recording_dish_design_correction",
        "schema_version": 1,
        "description": "test",
        "corrections": records,
    }))
    monkeypatch.setattr(dish_design_module, "_corrections", lambda: dish_design_module._load_corrections(path))
    return path


def _stale_recording(tmp_path: Path) -> Path:
    recording = tmp_path / "rec"
    _write(recording, {"2010093": _camera("palm2", rim="palm1"), "2010095": _camera("palm2")})
    return recording


def test_a_recorded_correction_accepts_exactly_its_stale_labels(tmp_path: Path, monkeypatch) -> None:
    recording = _stale_recording(tmp_path)
    _use(monkeypatch, tmp_path, [_record("2010093", _contract_sha(recording))])

    assert recording_dish_design(recording, "2010093") == "palm2"
    assert recording_dish_design(recording, "2010093", declared="palm2") == "palm2"
    assert recording_dish_design_correction(recording, "2010093") == "fix_2010093"
    # A camera that needed no correction names none.
    assert recording_dish_design(recording, "2010095") == "palm2"
    assert recording_dish_design_correction(recording, "2010095") is None


def test_without_a_record_the_disagreement_is_still_refused(tmp_path: Path, monkeypatch) -> None:
    recording = _stale_recording(tmp_path)
    _use(monkeypatch, tmp_path, [])

    with pytest.raises(RecordingGeometryError, match="disagrees with tank_design_id 'palm2'"):
        recording_dish_design(recording, "2010093")
    with pytest.raises(RecordingGeometryError, match="disagrees with tank_design_id 'palm2'"):
        recording_dish_design_correction(recording, "2010093")


def test_a_contract_whose_bytes_changed_is_refused(tmp_path: Path, monkeypatch) -> None:
    recording = _stale_recording(tmp_path)
    _use(monkeypatch, tmp_path, [_record("2010093", _contract_sha(recording))])
    path = recording / GEOMETRY_CONTRACT_RELATIVE
    path.write_bytes(path.read_bytes() + b"\n")  # same JSON, different bytes

    with pytest.raises(RecordingGeometryError, match="disagrees with tank_design_id"):
        recording_dish_design(recording, "2010093")


@pytest.mark.parametrize(
    "change",
    ["other_camera", "third_stale_label", "different_stale_value", "corrected_to_other_design", "one_path_only"],
)
def test_a_correction_that_does_not_match_exactly_is_refused(tmp_path: Path, monkeypatch, change: str) -> None:
    recording = tmp_path / "rec"
    camera = _camera("palm2", rim="palm1")
    if change == "third_stale_label":
        camera["daily_registration_geometry"]["recording_snapshot_entry"]["extra"] = {
            "physical_geometry": {"dish_design_id": "palm1"}
        }
    if change == "different_stale_value":
        camera = _camera("palm2", rim="palm3")
    _write(recording, {"2010093": camera, "2010094": copy.deepcopy(_camera("palm2", rim="palm1"))})
    sha = _contract_sha(recording)
    record = {
        "other_camera": _record("2010094", sha),
        "third_stale_label": _record("2010093", sha),
        "different_stale_value": _record("2010093", sha),
        "corrected_to_other_design": _record("2010093", sha, dish_design_id="palm3"),
        "one_path_only": _record("2010093", sha, stale_label_paths=[f"cameras.2010093.{_INNER}"]),
    }[change]
    _use(monkeypatch, tmp_path, [record])

    with pytest.raises(RecordingGeometryError, match="disagrees with tank_design_id"):
        recording_dish_design(recording, "2010093")


@pytest.mark.parametrize(
    "overrides",
    [
        {"geometry_contract_sha256": "ab" * 31},
        {"geometry_contract_sha256": "AB" * 32},
        {"dish_design_id": "palm1"},
        {"stale_label_paths": []},
        {"stale_label_paths": ["cameras.2010094." + _INNER]},
        {"approved_by": ""},
        {"unexpected": "key"},
    ],
)
def test_a_malformed_correction_record_is_refused(tmp_path: Path, monkeypatch, overrides: dict) -> None:
    recording = _stale_recording(tmp_path)
    _use(monkeypatch, tmp_path, [_record("2010093", _contract_sha(recording), **overrides)])

    with pytest.raises(RecordingGeometryError, match="correction"):
        recording_dish_design(recording, "2010093")


def test_duplicate_corrections_are_refused(tmp_path: Path, monkeypatch) -> None:
    recording = _stale_recording(tmp_path)
    sha = _contract_sha(recording)
    _use(monkeypatch, tmp_path, [_record("2010093", sha), _record("2010093", sha, correction_id="again")])

    with pytest.raises(RecordingGeometryError, match="duplicate correction"):
        recording_dish_design(recording, "2010093")


def test_the_shipped_corrections_are_the_four_approved_2026_12_07_cameras() -> None:
    records = dish_design_module._load_corrections(dish_design_module.CORRECTIONS_PATH)

    assert sorted((camera, sha[:12]) for camera, sha in records) == [
        ("2010093", "2b58e22bfe96"), ("2010093", "fa2ec7dc3116"),
        ("2010094", "2b58e22bfe96"), ("2010094", "fa2ec7dc3116"),
    ]
    for record in records.values():
        assert (record["stale_dish_design_id"], record["dish_design_id"]) == ("palm1", "palm2")
        assert record["approved_by"] == "Jeremy Delahanty"


# --- Migration 084: recordings.dish_design_correction_id ---------------------


def test_migration_084_is_additive_and_adds_the_column(tmp_path: Path) -> None:
    assert 84 in ADDITIVE_MIGRATIONS
    assert LATEST_MIGRATION_VERSION >= 84
    path = tmp_path / "r.sqlite"
    registry = Registry(path)
    try:
        columns = {row[1] for row in registry.conn.execute("PRAGMA table_info(recordings);")}
        assert "dish_design_correction_id" in columns
        # A registry at 083 (no column, no 084 row) gains the column on open.
        registry.conn.execute("ALTER TABLE recordings DROP COLUMN dish_design_correction_id;")
        registry.conn.execute("DELETE FROM schema_version WHERE version >= 84;")
        registry.conn.commit()
    finally:
        registry.close()
    registry = Registry(path)
    try:
        columns = {row[1] for row in registry.conn.execute("PRAGMA table_info(recordings);")}
        versions = {row[0] for row in registry.conn.execute("SELECT version FROM schema_version;")}
    finally:
        registry.close()
    assert "dish_design_correction_id" in columns
    assert 84 in versions


def test_one_read_returns_the_design_and_its_correction(tmp_path: Path, monkeypatch) -> None:
    recording = _stale_recording(tmp_path)
    _use(monkeypatch, tmp_path, [_record("2010093", _contract_sha(recording))])

    assert recording_dish_design_and_correction(recording, "2010093") == ("palm2", "fix_2010093")
    assert recording_dish_design_and_correction(recording, "2010095") == ("palm2", None)
    assert recording_dish_design_and_correction(None, "2010093", declared="x") == ("x", None)
    assert recording_dish_design_fields(recording, "2010093") == {
        "dish_design": "palm2", "dish_design_correction_id": "fix_2010093",
    }


def test_current_source_import_projects_the_correction_it_relied_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = clipped._write_current_clipped_recording
    camera = str(clipped.CAMERA)

    def with_stale_contract(*args, **kwargs):
        recording = original(*args, **kwargs)
        _write(recording, {camera: _camera("palm2", rim="palm1")})
        _use(monkeypatch, tmp_path, [_record(camera, _contract_sha(recording))])
        return recording

    monkeypatch.setattr(clipped, "_write_current_clipped_recording", with_stale_contract)
    registry = clipped._registered_crop_collection(tmp_path, monkeypatch)
    try:
        rows = registry.conn.execute(
            "SELECT dish_design, dish_design_correction_id FROM recordings;"
        ).fetchall()
    finally:
        registry.close()

    assert [tuple(row) for row in rows] == [("palm2", f"fix_{camera}")]


def test_historical_upsert_keeps_the_correction_with_its_design(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "r.sqlite")
    try:
        def row():
            return tuple(registry.conn.execute(
                "SELECT dish_design, dish_design_correction_id FROM recordings WHERE recording_id='r';"
            ).fetchone())

        registry.upsert_recording(recording_id="r", dish_design="palm2", dish_design_correction_id="fix")
        assert row() == ("palm2", "fix")
        # An upsert that says nothing about the design leaves both alone.
        registry.upsert_recording(recording_id="r", rig_id="omnifin0")
        assert row() == ("palm2", "fix")
        # A design resolved without a correction clears the stale one.
        registry.upsert_recording(recording_id="r", dish_design="palm2")
        assert row() == ("palm2", None)
    finally:
        registry.close()
