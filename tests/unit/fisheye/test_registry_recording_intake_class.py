"""Migration 088: ``recordings.intake_class``, its triggers and the two views.

Nothing writes the column yet, so these tests set it with plain SQL, the way
the registration step will: in the INSERT that creates the ``recordings`` row.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from pathlib import Path

import pytest

from fisheye.registry.db import Registry
from fisheye.registry.migrations import (
    ADDITIVE_MIGRATIONS,
    LATEST_MIGRATION_VERSION,
    MIGRATION_METHODS,
)
from fisheye.registry.recording_discovery import RECORDING_DISCOVERY_V1_SQL
from fisheye.registry.recording_identity_authority import IDENTITY_REVISION_SCHEMA_ID
from fisheye.registry.recording_intake_class import (
    DUPLICATE_FRAME_TABLE_MESSAGE,
    DUPLICATE_FRAME_TABLE_TRIGGER,
    EXTERNAL_UNSEALED_INTAKE_CLASS,
    IDENTITY_BOUND_MESSAGE,
    IMMUTABILITY_TRIGGER,
    IMMUTABLE_MESSAGE,
    INTAKE_CLASSES,
    SEALED_TRANSFER_INTAKE_CLASS,
    UNKNOWN_VALUE_MESSAGE,
    VALUE_INSERT_TRIGGER,
    VALUE_UPDATE_TRIGGER,
)
from fisheye.registry.recording_overview_view import RECORDING_OVERVIEW_V2_SQL
from fisheye.shared.source_recording_identity import (
    SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID,
)

from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template

VERSION = 88
PREVIOUS = VERSION - 1
T0 = "2026-01-01T00:00:00Z"
EXTERNAL = EXTERNAL_UNSEALED_INTAKE_CLASS
SEALED = SEALED_TRANSFER_INTAKE_CLASS
NEW_TRIGGERS = {
    VALUE_INSERT_TRIGGER,
    VALUE_UPDATE_TRIGGER,
    IMMUTABILITY_TRIGGER,
    DUPLICATE_FRAME_TABLE_TRIGGER,
}
REDEFINED_VIEWS = {"recording_overview", "recording_discovery"}
NEW_VIEW_COLUMNS = ["intake_class", "intake_class_label"]
# sha256 of sqlite_master.sql of the two views in a registry built by
# origin/main a08383364 (schema 87), before this migration existed.
SCHEMA_87_VIEW_SQL_SHA256 = {
    "recording_overview": "a8e67680b6c260a4982298c791c214df0294a45f4712dfb18df0d33346aa0b89",
    "recording_discovery": "7b81e03e15bae9291cdad075bd048368acf6ba3d7dd6c1af5067882ca6a4d9fd",
}
# sha256 of sqlite_master.sql of everything migration 088 creates, as stored by
# a registry at schema 88. The registry owner's rehearsal on a copy of the live
# registry (2026-12-26, commit 215b12015) stored the same two view texts. Once
# 088 is applied to a registry this text must not drift: a later change to a
# view builder or to the allowed classes has to freeze the 088 text first, the
# way 080 and 085 were frozen here.
SCHEMA_88_SQL_SHA256 = {
    "recording_overview": "eb1efcfe46ff21d9d5448d01e10b56cbb370aabeea6b134eb5cefe86ea95e5dd",
    "recording_discovery": "4b6af97af8f9e783da7dc346033afb4d1cedc19912f24de465d7532fd33cba27",
    VALUE_INSERT_TRIGGER: "dfda4f75ceb7e9d447b2d3ce701d82afd61aa89f55c5f6fa33dc5c8c943c7145",
    VALUE_UPDATE_TRIGGER: "7f807a9d348b6f6afda22d522fe88edefb580f041be9d5b25c838b8e8f753388",
    IMMUTABILITY_TRIGGER: "2bda1494b8d5d494fbf1f22b84b110cf39b6a83b8073df857b8aaaab7e0deb10",
    DUPLICATE_FRAME_TABLE_TRIGGER: "8a3ac2204463d654db25ab8e93d4610515d27f6a52cbac082674aeb7437381c9",
}
CONTEXT_COLUMNS = ("rig_id", "arena_id", "camera_id", "protocol_name", "canvas_name", "dish_design")
PROVENANCE_SUBJECT_COLUMNS = (
    "species", "dpf_at_acquisition", "line_strain", "genotype", "sex", "subject_count",
)
DCC_SUBJECT_COLUMNS = PROVENANCE_SUBJECT_COLUMNS + (
    "subject_id", "subject_ids_json", "dish_id", "cross_id", "species_values_json",
    "dpf_values_json",
)
PLANTED = {
    "rig_id": "rig_p", "arena_id": "arena_p", "camera_id": "cam_p", "canvas_name": "canvas_p",
    "protocol_name": "proto_p", "dish_design": "dish_p", "species": "Danio rerio",
    "dpf_at_acquisition": 7, "line_strain": "AB", "genotype": "AB", "sex": "unknown",
    "subject_count": 3,
}


# --- registries --------------------------------------------------------------


class _RegistryAtPrevious(Registry):
    """Opens a registry without applying migration 088 or later."""

    def _schema_migrations(self):
        return [item for item in super()._schema_migrations() if item[0] <= PREVIOUS]


class _RegistryAtThisMigration(Registry):
    """Opens a registry without applying any migration after 088."""

    def _schema_migrations(self):
        return [item for item in super()._schema_migrations() if item[0] <= VERSION]


@pytest.fixture(scope="module")
def previous_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An empty registry built from scratch by migrations 1..87."""

    path = tmp_path_factory.mktemp("schema_previous") / "registry.sqlite"
    _RegistryAtPrevious(path).close()
    return path


def _previous_registry(template: Path, path: Path) -> Registry:
    shutil.copyfile(template, path)
    return _RegistryAtPrevious(path)


def _schema(conn: sqlite3.Connection) -> dict[tuple[str, str], tuple]:
    """Every stored object: its table, its text and, for tables and views, its columns."""

    objects = {}
    rows = conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master;").fetchall()
    for kind, name, table, sql in rows:
        columns = None
        if kind in ("table", "view"):
            columns = tuple(
                tuple(row) for row in conn.execute(f"PRAGMA table_xinfo('{name}');").fetchall()
            )
        objects[(kind, name)] = (table, sql, columns)
    return objects


# --- seeding -----------------------------------------------------------------


def _recording(registry: Registry, recording_id: str, *, intake_class: str | None = None,
               **fields) -> None:
    """One ``recordings`` row, the class written by the INSERT that creates it."""

    values = {
        "recording_id": recording_id, "session_uuid": f"session-{recording_id}",
        "recording_name": recording_id, "recording_type": "behavior",
        "recording_path": f"/rec/{recording_id}", "created_utc": T0, "updated_utc": T0,
        "intake_class": intake_class, **fields,
    }
    registry.conn.execute(
        f"INSERT INTO recordings ({', '.join(values)}) "
        f"VALUES ({', '.join(':' + name for name in values)});",
        values,
    )


def _dataset(registry: Registry, dataset_id: str, recording_id: str, *,
             last_seen: str = "2026-11-01T00:00:00Z", **planted) -> None:
    """A source analysis dataset whose ``provenance`` row holds ``planted``."""

    registry.upsert_dataset(
        dataset_id, session_uuid=f"session-{recording_id}",
        zarr_path=Path(f"/rec/{recording_id}/zarr/{dataset_id}.zarr"), recording_id=recording_id,
        artifact_kind="source_recording", zarr_origin="source", zarr_use="analysis",
    )
    registry.conn.execute(
        "UPDATE datasets SET last_seen_utc = ? WHERE dataset_id = ?;", (last_seen, dataset_id),
    )
    registry.upsert_provenance(
        dataset_id, provenance={}, context={}, protocol_name=None, protocol_hash=None,
        acquisition={},
    )
    if planted:
        registry.conn.execute(
            f"UPDATE provenance SET {', '.join(f'{name} = :{name}' for name in planted)} "
            "WHERE dataset_id = :dataset_id;",
            {**planted, "dataset_id": dataset_id},
        )


def _subject(registry: Registry, recording_id: str, dataset_id: str, subject_id: str,
             **fields) -> None:
    values = {
        "recording_id": recording_id, "subject_id": subject_id, "dataset_id": dataset_id,
        "created_utc": T0, "updated_utc": T0, **fields,
    }
    registry.conn.execute(
        f"INSERT INTO recording_subjects ({', '.join(values)}) "
        f"VALUES ({', '.join(':' + name for name in values)});",
        values,
    )


def _seed_fallbacks(registry: Registry, *, intake_class: str | None = None,
                    prefix: str = "") -> None:
    """Recordings that reach every fallback of the two views.

    With ``intake_class`` unset the rows are written the way code older than
    migration 088 writes them, so the same seed runs on a schema-87 registry.
    """

    def recording(name: str, **fields) -> str:
        recording_id = f"{prefix}{name}"
        if intake_class is None:
            registry.upsert_recording(
                recording_id=recording_id, session_uuid=f"session-{recording_id}",
                recording_name=recording_id, recording_type="behavior",
                recording_path=f"/rec/{recording_id}", **fields,
            )
        else:
            _recording(registry, recording_id, intake_class=intake_class, **fields)
        return recording_id

    # Nothing on the recording row: every context field and the subject come
    # from provenance (count-only subject).
    rid = recording("ctx", started_utc="2026-06-23T16-01-09Z")
    _dataset(registry, f"{rid}-a", rid, **PLANTED)
    # An older analysis dataset with another dish: the overview's dish reads every dataset.
    _dataset(registry, f"{rid}-old", rid, last_seen="2026-10-01T00:00:00Z", dish_design="dish_old")
    # The recording row has its own values (one with surrounding blanks): they win.
    rid = recording(
        "own", rig_id="rig_r", arena_id="arena_r", camera_id="cam_r", canvas_name=" canvas_r ",
        protocol_name="proto_r", dish_design=" dish_r ",
    )
    _dataset(registry, f"{rid}-a", rid, **PLANTED)
    # Blank values on the recording row fall back like NULL ones.
    rid = recording("blank", rig_id="  ", canvas_name="", dish_design="")
    _dataset(registry, f"{rid}-a", rid, **PLANTED)
    # Blank on the recording row and nothing in provenance: the blank is shown.
    rid = recording("blank_only", rig_id="  ", camera_id="cam_r")
    _dataset(registry, f"{rid}-a", rid)
    # A legacy fish id in provenance.
    rid = recording("legacy_fish")
    _dataset(registry, f"{rid}-a", rid, fish_id="fish-legacy", species="Danio rerio",
             dpf_at_acquisition=6, genotype="AB")
    # Declared subjects, fewer than the provenance count: 'partial'.
    rid = recording("declared")
    _dataset(registry, f"{rid}-a", rid, **PLANTED)
    for subject_id in ("fish-b", "fish-a"):
        _subject(registry, rid, f"{rid}-a", f"{prefix}{subject_id}", species="Danionella cerebrum",
                 dpf_at_acquisition=5, sex="female", genotype="g", line_strain="l")
    # No dataset at all.
    recording("empty", camera_id="cam_r")
    registry.conn.commit()


def _view_rows(conn: sqlite3.Connection, view: str) -> tuple[list[str], dict[str, dict]]:
    cursor = conn.execute(f"SELECT * FROM {view};")
    names = [item[0] for item in cursor.description]
    rows = [dict(zip(names, row)) for row in cursor.fetchall()]
    ids = [row["recording_id"] for row in rows]
    assert len(ids) == len(set(ids)), ids
    return names, {row["recording_id"]: row for row in rows}


# --- identity rows -----------------------------------------------------------


def _evidence(conn: sqlite3.Connection, seed: str, *, minting: dict | None = None) -> str:
    """Insert one identity claim; ``minting`` is the optional external block."""

    digest = hashlib.sha256(seed.encode()).hexdigest()
    claim = {
        "schema_id": SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID, "claim_sha256": digest,
        "identity": {"seed": seed},
    }
    if minting is not None:
        claim["session_id_minting"] = minting
    conn.execute(
        "INSERT INTO recording_identity_evidence (evidence_digest, schema_id, evidence_json) "
        "VALUES (?, ?, ?);",
        (digest, SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID, json.dumps(claim, sort_keys=True)),
    )
    return digest


def _minting(frame_table: str, camera_serial: str = "2010093") -> dict:
    return {
        "profile": "palette.external_session_id_minting.v1", "camera_serial": camera_serial,
        "frame_table_sha256": hashlib.sha256(frame_table.encode()).hexdigest(),
    }


def _id36(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()[:36]


def _revision(conn: sqlite3.Connection, recording_id: str, digest: str, *, revision: int = 1) -> None:
    """Insert an initial revision, or the correction that follows ``revision - 1``."""

    correction = revision > 1
    conn.execute(
        """
        INSERT INTO recording_identity_revisions(
            identity_snapshot_id, identity_scope_id, recording_id, session_uuid,
            identity_revision, supersedes_identity_snapshot_id, schema_id, revision_kind,
            decided_by, decided_at_utc, correction_reason, evidence_digest,
            initiating_dataset_id, registry_schema_version
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'tester', ?, ?, ?, ?, ?);
        """,
        (
            _id36(f"snapshot-{recording_id}-{revision}"), _id36(f"scope-{recording_id}"),
            recording_id, f"session-{recording_id}", revision,
            _id36(f"snapshot-{recording_id}-{revision - 1}") if correction else None,
            IDENTITY_REVISION_SCHEMA_ID, "correction" if correction else "initial", T0,
            "corrected evidence" if correction else None, digest, f"{recording_id}-a", VERSION,
        ),
    )


def _bind_identity(conn: sqlite3.Connection, recording_id: str, *, minting: dict | None = None) -> None:
    """Give an existing ``recordings`` row its identity revision and current pointer."""

    _revision(conn, recording_id, _evidence(conn, f"claim-{recording_id}", minting=minting))
    conn.execute(
        "INSERT INTO recording_identity_current(identity_scope_id, recording_id, session_uuid, "
        "identity_snapshot_id, identity_revision, updated_at_utc) VALUES (?, ?, ?, ?, 1, ?);",
        (_id36(f"scope-{recording_id}"), recording_id, f"session-{recording_id}",
         _id36(f"snapshot-{recording_id}-1"), T0),
    )


def _class_of(conn: sqlite3.Connection, recording_id: str):
    return conn.execute(
        "SELECT intake_class FROM recordings WHERE recording_id = ?;", (recording_id,)
    ).fetchone()[0]


def _set_class(conn: sqlite3.Connection, recording_id: str, value) -> None:
    conn.execute(
        "UPDATE recordings SET intake_class = ? WHERE recording_id = ?;", (value, recording_id)
    )


# --- migration ---------------------------------------------------------------


def test_migration_088_is_registered_and_additive() -> None:
    assert (VERSION, "recording_intake_class", "_migration_088_recording_intake_class") in MIGRATION_METHODS
    assert VERSION in ADDITIVE_MIGRATIONS
    assert LATEST_MIGRATION_VERSION >= VERSION
    assert INTAKE_CLASSES == ("sealed_transfer_v2", "external_unsealed_v1")


def test_from_scratch_and_upgraded_registries_have_the_same_schema(
    previous_template: Path, tmp_path: Path,
) -> None:
    upgraded_path = tmp_path / "upgraded.sqlite"
    old = _previous_registry(previous_template, upgraded_path)
    assert old.conn.execute("SELECT MAX(version) FROM schema_version;").fetchone()[0] == PREVIOUS
    assert "intake_class" not in {
        row["name"] for row in old.conn.execute("PRAGMA table_info(recordings);")
    }
    old.close()

    upgraded = Registry(upgraded_path)
    fresh = Registry(tmp_path / "fresh.sqlite")
    try:
        assert tuple(upgraded.conn.execute(
            "SELECT version, additive FROM schema_version WHERE version = ?;", (VERSION,)
        ).fetchone()) == (VERSION, 1)
        assert upgraded.conn.execute("PRAGMA user_version;").fetchone()[0] == LATEST_MIGRATION_VERSION
        upgraded_schema, fresh_schema = _schema(upgraded.conn), _schema(fresh.conn)
    finally:
        upgraded.close()
        fresh.close()

    assert sorted(upgraded_schema) == sorted(fresh_schema)
    assert upgraded_schema == fresh_schema


def test_upgrade_touches_only_recordings_the_two_views_and_the_new_triggers(
    previous_template: Path, tmp_path: Path,
) -> None:
    path = tmp_path / "registry.sqlite"
    old = _previous_registry(previous_template, path)
    before = _schema(old.conn)
    old.close()
    registry = Registry(path)
    try:
        after = _schema(registry.conn)
    finally:
        registry.close()

    assert set(before) <= set(after)
    assert {key for key in after if key not in before} == {("trigger", name) for name in NEW_TRIGGERS}
    # Every table, index, trigger and view that existed at 87 keeps its stored
    # text byte for byte, except the three objects the migration redefines.
    # That includes recording_stage_runs and recording_processing, which read
    # recording_overview and are not recreated.
    redefined = {("table", "recordings")} | {("view", name) for name in REDEFINED_VIEWS}
    changed = {key for key in before if before[key] != after[key]}
    assert changed == redefined
    for name in ("recording_stage_runs", "recording_processing"):
        assert ("view", name) in before
        assert before[("view", name)] == after[("view", name)]

    old_table, old_sql, old_columns = before[("table", "recordings")]
    new_table, new_sql, new_columns = after[("table", "recordings")]
    assert new_table == old_table
    assert new_sql == old_sql[:-1] + ", intake_class TEXT)"
    assert new_columns[:-1] == old_columns
    cid, name, declared, notnull, default, pk, hidden = new_columns[-1]
    assert (name, declared, notnull, default, pk, hidden) == ("intake_class", "TEXT", 0, None, 0, 0)

    for view in REDEFINED_VIEWS:
        old_names = [column[1] for column in before[("view", view)][2]]
        new_names = [column[1] for column in after[("view", view)][2]]
        assert new_names == old_names + NEW_VIEW_COLUMNS, view


def test_schema_87_view_text_is_what_main_stored(previous_template: Path) -> None:
    # Migrations 080 and 085 execute frozen definitions. If they drifted, a
    # registry built from scratch would differ from every upgraded one.
    conn = sqlite3.connect(f"file:{previous_template}?mode=ro", uri=True)
    try:
        stored = dict(conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'view' AND name IN (?, ?);",
            tuple(SCHEMA_87_VIEW_SQL_SHA256),
        ).fetchall())
    finally:
        conn.close()
    assert {
        name: hashlib.sha256(sql.encode("utf-8")).hexdigest() for name, sql in stored.items()
    } == SCHEMA_87_VIEW_SQL_SHA256


def test_schema_88_text_is_what_migration_088_stored(tmp_path: Path) -> None:
    # Built from scratch by migrations 1..88, so a later migration that
    # redefines a view does not move these hashes; a change to what 088
    # itself executes does.
    registry = _RegistryAtThisMigration(tmp_path / "schema_88.sqlite")
    try:
        marks = ", ".join("?" for _ in SCHEMA_88_SQL_SHA256)
        stored = dict(registry.conn.execute(
            f"SELECT name, sql FROM sqlite_master WHERE name IN ({marks});",
            tuple(SCHEMA_88_SQL_SHA256),
        ).fetchall())
    finally:
        registry.close()
    assert {
        name: hashlib.sha256(sql.encode("utf-8")).hexdigest() for name, sql in stored.items()
    } == SCHEMA_88_SQL_SHA256


def test_no_source_file_replaces_a_recordings_row() -> None:
    # INSERT OR REPLACE is a delete plus an insert: on a recordings row that
    # has no identity yet it would replace the intake class without firing the
    # immutability trigger.
    source_root = Path(__file__).resolve().parents[3] / "src"
    pattern = re.compile(r"REPLACE\s+INTO\s+recordings\b", re.IGNORECASE)
    offenders = sorted(
        str(path.relative_to(source_root))
        for path in source_root.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    )
    assert offenders == []


def test_existing_rows_stay_unlabelled_and_keep_every_earlier_view_value(
    previous_template: Path, tmp_path: Path,
) -> None:
    path = tmp_path / "registry.sqlite"
    old = _previous_registry(previous_template, path)
    _seed_fallbacks(old)
    views = ("recording_overview", "recording_discovery", "recording_processing")
    before = {view: _view_rows(old.conn, view) for view in views}
    counts = {
        table: old.conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
        for table in ("recordings", "datasets", "provenance", "recording_subjects")
    }
    old.close()

    # The seed reaches the fallbacks this test is about.
    overview, discovery = before["recording_overview"][1], before["recording_discovery"][1]
    assert [overview["ctx"][name] for name in CONTEXT_COLUMNS[:-1]] == [
        "rig_p", "arena_p", "cam_p", "proto_p", "canvas_p"]
    assert sorted(overview["ctx"]["dish_design"].split(",")) == ["dish_old", "dish_p"]
    assert [overview["own"][name] for name in CONTEXT_COLUMNS] == [
        "rig_r", "arena_r", "cam_r", "proto_r", "canvas_r", "dish_r"]
    assert (overview["blank"]["rig_id"], overview["blank_only"]["rig_id"]) == ("rig_p", "  ")
    assert [discovery["ctx"][name] for name in PROVENANCE_SUBJECT_COLUMNS] == [
        "Danio rerio", 7, "AB", "AB", "unknown", 3]
    assert {rid: row["subject_identity_status"] for rid, row in discovery.items()} == {
        "ctx": "count_only", "own": "count_only", "blank": "count_only", "blank_only": "missing",
        "legacy_fish": "legacy_explicit", "declared": "partial", "empty": None,
    }

    registry = Registry(path)
    try:
        assert registry.conn.execute("PRAGMA user_version;").fetchone()[0] == LATEST_MIGRATION_VERSION
        for table, count in counts.items():
            assert registry.conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0] == count
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM recordings WHERE intake_class IS NOT NULL;"
        ).fetchone()[0] == 0
        for view in views:
            old_names, old_rows = before[view]
            new_names, new_rows = _view_rows(registry.conn, view)
            added = [] if view == "recording_processing" else NEW_VIEW_COLUMNS
            assert new_names == old_names + added, view
            assert sorted(new_rows) == sorted(old_rows) and len(old_rows) == 7, view
            for recording_id, old_row in old_rows.items():
                new_row = new_rows[recording_id]
                assert {name: new_row[name] for name in old_names} == old_row, (view, recording_id)
                if added:
                    assert (new_row["intake_class"], new_row["intake_class_label"]) == (
                        None, "not_recorded"), (view, recording_id)
    finally:
        registry.close()


def _frozen_views(conn: sqlite3.Connection) -> None:
    """The 080 overview and the 085 discovery as temp views beside the current ones."""

    conn.execute(RECORDING_OVERVIEW_V2_SQL.replace(
        "CREATE VIEW recording_overview AS", "CREATE TEMP VIEW previous_overview AS"))
    assert RECORDING_DISCOVERY_V1_SQL.count("recording_overview") == 1
    conn.execute(
        RECORDING_DISCOVERY_V1_SQL
        .replace("CREATE VIEW recording_discovery AS", "CREATE TEMP VIEW previous_discovery AS")
        .replace("FROM recording_overview ro", "FROM previous_overview ro")
    )
    assert [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_temp_master WHERE sql LIKE '%previous_overview ro%';"
    )] == ["previous_discovery"]


@pytest.mark.parametrize("intake_class", [None, SEALED])
def test_a_row_that_is_not_external_reads_as_the_previous_definitions_read_it(
    tmp_path: Path, intake_class,
) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        if intake_class is None:
            _seed_fallbacks(registry)
        else:
            _seed_fallbacks(registry, intake_class=intake_class)
        _frozen_views(registry.conn)
        for view, previous in (("recording_overview", "previous_overview"),
                               ("recording_discovery", "previous_discovery")):
            old_names, old_rows = _view_rows(registry.conn, previous)
            new_names, new_rows = _view_rows(registry.conn, view)
            assert new_names == old_names + NEW_VIEW_COLUMNS
            assert len(old_rows) == 7
            for recording_id, old_row in old_rows.items():
                new_row = new_rows[recording_id]
                assert {name: new_row[name] for name in old_names} == old_row, (view, recording_id)
                assert (new_row["intake_class"], new_row["intake_class_label"]) == (
                    intake_class, intake_class or "not_recorded")
    finally:
        registry.close()


def test_upsert_recording_leaves_the_class_alone(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        registry.upsert_recording(recording_id="plain", session_uuid="s", rig_id="rig_a")
        assert _class_of(registry.conn, "plain") is None
        _recording(registry, "ext", intake_class=EXTERNAL, camera_id="cam_r")
        registry.upsert_recording(recording_id="ext", session_uuid="session-ext", rig_id="rig_b")
        row = registry.conn.execute(
            "SELECT rig_id, intake_class FROM recordings WHERE recording_id = 'ext';").fetchone()
        assert tuple(row) == ("rig_b", EXTERNAL)
    finally:
        registry.close()


# --- value triggers ----------------------------------------------------------

ACCEPTED = [None, SEALED, EXTERNAL]
REFUSED = ["not_recorded", "", "legacy", " sealed_transfer_v2", "SEALED_TRANSFER_V2", 1,
           b"sealed_transfer_v2"]


@pytest.mark.parametrize("value", ACCEPTED)
def test_insert_and_update_accept_null_and_the_two_classes(tmp_path: Path, value) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _recording(registry, "inserted", intake_class=value)
        assert _class_of(registry.conn, "inserted") == value
        _recording(registry, "updated")
        _set_class(registry.conn, "updated", value)
        assert _class_of(registry.conn, "updated") == value
    finally:
        registry.close()


@pytest.mark.parametrize("value", REFUSED)
def test_insert_and_update_refuse_any_other_value(tmp_path: Path, value) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(sqlite3.IntegrityError, match=UNKNOWN_VALUE_MESSAGE):
            _recording(registry, "inserted", intake_class=value)
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0
        _recording(registry, "updated")
        with pytest.raises(sqlite3.IntegrityError, match=UNKNOWN_VALUE_MESSAGE):
            _set_class(registry.conn, "updated", value)
        assert _class_of(registry.conn, "updated") is None
        # Also refused on a row whose class is set: no stored value but the two.
        _recording(registry, "classed", intake_class=SEALED)
        with pytest.raises(sqlite3.IntegrityError):
            _set_class(registry.conn, "classed", value)
        assert _class_of(registry.conn, "classed") == SEALED
    finally:
        registry.close()


# --- immutability ------------------------------------------------------------


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize(("start", "new"), [(EXTERNAL, SEALED), (EXTERNAL, None), (SEALED, EXTERNAL),
                                            (SEALED, None)])
def test_a_class_that_is_set_cannot_change(tmp_path: Path, bound: bool, start, new) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _recording(registry, "rec", intake_class=start)
        if bound:
            _bind_identity(registry.conn, "rec")
        with pytest.raises(sqlite3.IntegrityError, match=IMMUTABLE_MESSAGE):
            _set_class(registry.conn, "rec", new)
        assert _class_of(registry.conn, "rec") == start
    finally:
        registry.close()


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("value", ACCEPTED)
def test_writing_the_same_class_again_passes(tmp_path: Path, bound: bool, value) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _recording(registry, "rec", intake_class=value)
        if bound:
            _bind_identity(registry.conn, "rec")
        _set_class(registry.conn, "rec", value)
        # An update that does not name the column is not this trigger's business.
        registry.conn.execute("UPDATE recordings SET rig_id = 'rig_a' WHERE recording_id = 'rec';")
        assert _class_of(registry.conn, "rec") == value
    finally:
        registry.close()


@pytest.mark.parametrize("value", [SEALED, EXTERNAL])
def test_an_unlabelled_recording_gains_a_class_only_before_it_has_an_identity(
    tmp_path: Path, value,
) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _recording(registry, "unbound")
        _set_class(registry.conn, "unbound", value)
        assert _class_of(registry.conn, "unbound") == value

        _recording(registry, "bound")
        _bind_identity(registry.conn, "bound")
        with pytest.raises(sqlite3.IntegrityError, match=IDENTITY_BOUND_MESSAGE):
            _set_class(registry.conn, "bound", value)
        assert _class_of(registry.conn, "bound") is None
        registry.conn.commit()
    finally:
        registry.close()


# --- side doors --------------------------------------------------------------


def test_an_external_row_shows_its_own_context_and_no_fallback(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _seed_fallbacks(registry, intake_class=EXTERNAL, prefix="ext_")
        _seed_fallbacks(registry, prefix="old_")
        _, overview = _view_rows(registry.conn, "recording_overview")
        _, discovery = _view_rows(registry.conn, "recording_discovery")
        _, processing = _view_rows(registry.conn, "recording_processing")
        own = {
            row["recording_id"]: dict(row)
            for row in registry.conn.execute("SELECT * FROM recordings;").fetchall()
        }
    finally:
        registry.close()

    # The twin without a class reads the planted provenance values...
    assert [overview["old_ctx"][name] for name in CONTEXT_COLUMNS[:-1]] == [
        "rig_p", "arena_p", "cam_p", "proto_p", "canvas_p"]
    assert sorted(overview["old_ctx"]["dish_design"].split(",")) == ["dish_old", "dish_p"]
    assert discovery["old_ctx"]["assay_family"] == "unclassified"
    assert processing["old_ctx"]["protocol_name"] == "proto_p"
    # ...and the external row reads NULL: its recordings row has none of them.
    for view in (overview, discovery):
        assert [view["ext_ctx"][name] for name in CONTEXT_COLUMNS] == [None] * 6
        assert (view["ext_ctx"]["intake_class"], view["ext_ctx"]["intake_class_label"]) == (
            EXTERNAL, EXTERNAL)
    assert overview["ext_ctx"]["acquisition_dataset_id"] == "ext_ctx-a"
    assert discovery["ext_ctx"]["assay_family"] == "no_protocol"
    assert processing["ext_ctx"]["protocol_name"] is None

    # What the recordings row holds is shown, the camera included.
    for view in (overview, discovery):
        assert [view["ext_own"][name] for name in CONTEXT_COLUMNS] == [
            "rig_r", "arena_r", "cam_r", "proto_r", "canvas_r", "dish_r"]
        assert view["ext_empty"]["camera_id"] == "cam_r"
        assert view["ext_blank_only"]["camera_id"] == "cam_r"
    assert own["ext_empty"]["camera_id"] == "cam_r"
    # Blank on the recordings row stays as stored (rig) or NULL (canvas, dish),
    # exactly as for a row with no provenance to fall back to.
    assert (overview["ext_blank"]["rig_id"], overview["old_blank"]["rig_id"]) == ("  ", "rig_p")
    assert (overview["ext_blank"]["canvas_name"], overview["ext_blank"]["dish_design"]) == (None, None)
    assert overview["ext_blank"]["camera_id"] is None
    # Every external row: each context column is the recordings column
    # (trimmed, blank as NULL, for canvas and dish), never another table's.
    for recording_id, row in overview.items():
        if not recording_id.startswith("ext_"):
            continue
        stored = own[recording_id]
        for name in ("rig_id", "arena_id", "camera_id", "protocol_name"):
            assert row[name] == stored[name], (recording_id, name)
        for name in ("canvas_name", "dish_design"):
            assert row[name] == ((stored[name] or "").strip() or None), (recording_id, name)


def test_an_external_row_shows_a_subject_only_when_one_is_declared(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        _seed_fallbacks(registry, intake_class=EXTERNAL, prefix="ext_")
        _seed_fallbacks(registry, prefix="old_")
        _, discovery = _view_rows(registry.conn, "recording_discovery")
        context = {
            row["recording_id"]: row["subject_identity_status"]
            for row in registry.conn.execute(
                "SELECT recording_id, subject_identity_status FROM dataset_context_current "
                "WHERE dataset_id LIKE '%-a';"
            ).fetchall()
        }

        # The twins read the provenance defaults.
        assert [discovery["old_ctx"][name] for name in PROVENANCE_SUBJECT_COLUMNS] == [
            "Danio rerio", 7, "AB", "AB", "unknown", 3]
        assert discovery["old_ctx"]["subject_identity_status"] == "count_only"
        assert discovery["old_legacy_fish"]["subject_identity_status"] == "legacy_explicit"

        # External, no declared subject: nothing from provenance, status 'missing'.
        assert (context["ext_ctx"], context["ext_legacy_fish"]) == ("count_only", "legacy_explicit")
        for recording_id in ("ext_ctx", "ext_own", "ext_blank", "ext_blank_only", "ext_legacy_fish"):
            row = discovery[recording_id]
            assert [row[name] for name in DCC_SUBJECT_COLUMNS] == [None] * len(DCC_SUBJECT_COLUMNS)
            assert row["subject_identity_status"] == "missing", recording_id
            assert row["effective_subject_ids_json"] is None
            assert row["analysis_zarr_path"] == f"/rec/{recording_id}/zarr/{recording_id}-a.zarr"
        assert discovery["ext_empty"]["subject_identity_status"] is None

        # External with declared subjects ('partial': fewer than the provenance
        # count) shows them, from recording_subjects and not from provenance.
        declared, twin = discovery["ext_declared"], discovery["old_declared"]
        assert (declared["subject_identity_status"], context["ext_declared"]) == ("partial", "partial")
        assert [declared[name] for name in PROVENANCE_SUBJECT_COLUMNS] == [
            "Danionella cerebrum", 5, None, None, "female", 2]
        assert json.loads(declared["subject_ids_json"]) == ["ext_fish-a", "ext_fish-b"]
        assert json.loads(declared["effective_subject_ids_json"]) == ["ext_fish-a", "ext_fish-b"]
        assert json.loads(declared["species_values_json"]) == ["Danionella cerebrum"]
        for name in PROVENANCE_SUBJECT_COLUMNS + ("subject_identity_status", "species_values_json",
                                                  "dpf_values_json", "dish_id", "cross_id"):
            assert declared[name] == twin[name], name

        # A subject declared later shows ('explicit'), and only then.
        _subject(registry, "ext_blank_only", "ext_blank_only-a", "fish-late", species="Danio rerio",
                 dpf_at_acquisition=8)
        late = _view_rows(registry.conn, "recording_discovery")[1]["ext_blank_only"]
        assert (late["subject_identity_status"], late["species"], late["dpf_at_acquisition"],
                late["subject_count"], late["subject_id"]) == ("explicit", "Danio rerio", 8, 1, "fish-late")
    finally:
        registry.close()


# --- duplicate frame table ---------------------------------------------------


def _external(registry: Registry, recording_id: str) -> None:
    _recording(registry, recording_id, intake_class=EXTERNAL, camera_id="2010093")


def test_a_frame_table_registered_under_another_recording_id_is_refused(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        conn = registry.conn
        _external(registry, "first")
        _bind_identity(conn, "first", minting=_minting("table-1"))
        # The same frame table renamed to another camera serial: another recording id.
        _external(registry, "second")
        digest = _evidence(conn, "claim-second", minting=_minting("table-1", camera_serial="2010094"))
        with pytest.raises(sqlite3.IntegrityError, match=DUPLICATE_FRAME_TABLE_MESSAGE):
            _revision(conn, "second", digest)
        assert conn.execute(
            "SELECT COUNT(*) FROM recording_identity_revisions WHERE recording_id = 'second';"
        ).fetchone()[0] == 0
        # A different frame table registers, with the same camera serial too.
        _external(registry, "third")
        _bind_identity(conn, "third", minting=_minting("table-3"))
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM recording_identity_current;").fetchone()[0] == 2
    finally:
        registry.close()


def test_a_second_evidence_row_for_the_same_recording_id_passes(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        conn = registry.conn
        _external(registry, "rec")
        _bind_identity(conn, "rec", minting=_minting("table-1"))
        # A correction: new evidence, same recording id, same frame table.
        corrected = {**_minting("table-1"), "profile": "palette.external_session_id_minting.v2"}
        _revision(conn, "rec", _evidence(conn, "claim-rec-corrected", minting=corrected), revision=2)
        conn.commit()
        rows = conn.execute(
            "SELECT r.identity_revision, json_extract(e.evidence_json, "
            "'$.session_id_minting.frame_table_sha256') FROM recording_identity_revisions r "
            "JOIN recording_identity_evidence e USING (evidence_digest) ORDER BY 1;"
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            (1, corrected["frame_table_sha256"]), (2, corrected["frame_table_sha256"])]
        # The corrected evidence still shields the frame table from another recording id.
        _external(registry, "other")
        digest = _evidence(conn, "claim-other", minting=_minting("table-1"))
        with pytest.raises(sqlite3.IntegrityError, match=DUPLICATE_FRAME_TABLE_MESSAGE):
            _revision(conn, "other", digest)
    finally:
        registry.close()


def test_claims_without_the_minting_block_are_unaffected(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "registry.sqlite")
    try:
        conn = registry.conn
        _external(registry, "external")
        _bind_identity(conn, "external", minting=_minting("table-1"))
        # Many sealed recordings, none with the block, after an external one.
        for index in range(300):
            recording_id = f"sealed-{index:03d}"
            _recording(registry, recording_id, intake_class=SEALED)
            _bind_identity(conn, recording_id)
        # A block without a frame table checksum is not a claim about one.
        for recording_id, minting in (
            ("no-checksum", {"profile": "p", "camera_serial": "2010093"}),
            ("null-checksum", {"profile": "p", "camera_serial": "2010093", "frame_table_sha256": None}),
        ):
            _recording(registry, recording_id)
            _bind_identity(conn, recording_id, minting=minting)
        # An external recording still registers after all of them.
        _external(registry, "external-2")
        _bind_identity(conn, "external-2", minting=_minting("table-2"))
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM recording_identity_revisions;").fetchone()[0] == 304
        assert conn.execute(
            "SELECT COUNT(*) FROM recording_identity_evidence WHERE json_extract(evidence_json, "
            "'$.session_id_minting.frame_table_sha256') IS NOT NULL;"
        ).fetchone()[0] == 2
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []
    finally:
        registry.close()
