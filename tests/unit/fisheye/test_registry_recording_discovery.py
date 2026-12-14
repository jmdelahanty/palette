"""Migration 085: ``recording_discovery`` and ``protocol_assay_assignments``."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from fisheye.registry import protocol_assays
from fisheye.registry.db import Registry
from fisheye.registry.migrations import (
    ADDITIVE_MIGRATIONS,
    LATEST_MIGRATION_VERSION,
    MIGRATION_METHODS,
)
from fisheye.registry.protocol_assays import (
    AssignmentFileError,
    apply_assignments,
    build_report,
    load_assignment_file,
)

from tests.unit.fisheye.registry_test_fixtures import registry_from_empty_template

T0 = "2026-01-01T00:00:00Z"
FAMILIES = {"chaser": "Chasing dots.", "phototaxis": "Light choice."}


# --- seeding -----------------------------------------------------------------


def _recording(registry: Registry, recording_id: str, **fields) -> None:
    registry.upsert_recording(
        recording_id=recording_id, session_uuid=f"session-{recording_id}",
        recording_name=recording_id, recording_type="behavior",
        recording_path=fields.pop("recording_path", f"/rec/{recording_id}"), **fields,
    )


def _dataset(
    registry: Registry, dataset_id: str, recording_id: str, *, zarr_use: str = "analysis",
    last_seen: str = "2026-11-01T00:00:00Z", status: str = "active",
    provenance: dict | None = None, artifact_kind: str = "source_recording",
    zarr_origin: str = "source",
) -> None:
    registry.upsert_dataset(
        dataset_id, session_uuid=f"session-{recording_id}",
        zarr_path=Path(f"/rec/{recording_id}/zarr/{dataset_id}.zarr"), recording_id=recording_id,
        artifact_kind=artifact_kind, zarr_origin=zarr_origin, zarr_use=zarr_use,
    )
    registry.conn.execute(
        "UPDATE datasets SET last_seen_utc = ?, status = ? WHERE dataset_id = ?;",
        (last_seen, status, dataset_id),
    )
    registry.upsert_provenance(
        dataset_id, provenance=provenance or {}, context={}, protocol_name=None,
        protocol_hash=None, acquisition={},
    )


def _stream(registry: Registry, dataset_id: str, recording_id: str, rows: list[dict]) -> None:
    columns = [
        row["name"] for row in registry.conn.execute("PRAGMA table_info(acquisition_video_streams);")
    ]
    records = []
    for index, fields in enumerate(rows):
        record = {name: None for name in columns}
        record.update(
            stream_key=f"{dataset_id}:{index}", recording_id=recording_id, zarr_use="analysis",
            updated_utc=T0,
        )
        record.update(fields)
        records.append(record)
    registry.replace_acquisition_video_streams(dataset_id, records)


def _stimulus(
    registry: Registry, dataset_id: str, recording_id: str, run_id: str, *, latest: bool,
    modes: tuple[str, ...],
) -> None:
    registry.conn.execute(
        "INSERT OR IGNORE INTO stimulus_protocols (protocol_hash, protocol_name, step_count, "
        "protocol_json, definition_source, extracted_utc) VALUES ('h', 'p', 1, '{}', 'test', ?);",
        (T0,),
    )
    registry.conn.execute(
        """
        INSERT INTO recording_stimulus_runs (
            dataset_id, recording_id, stimulus_run_id, protocol_hash, protocol_name,
            is_latest, step_count, source_path, source_metadata_sha256, source_zarr_path,
            extracted_utc
        ) VALUES (?, ?, ?, 'h', 'p', ?, 1, 'stimulus', ?, '/z', ?)
        """,
        (dataset_id, recording_id, run_id, 1 if latest else 0, "c" * 64, T0),
    )
    for mode in modes:
        registry.conn.execute(
            "INSERT INTO recording_stimulus_modes (dataset_id, stimulus_run_id, stimulus_mode, "
            "step_count, total_duration_s) VALUES (?, ?, ?, 1, 10.0);",
            (dataset_id, run_id, mode),
        )


_CLASS_IDS = {"aggressive": 1, "inert": 3}


def _chasers(
    registry: Registry, dataset_id: str, recording_id: str, runs: dict[str, tuple[str, ...]],
) -> None:
    registry.replace_recording_chasers(dataset_id, [
        {
            "dataset_id": dataset_id, "recording_id": recording_id, "stimulus_run_id": run_id,
            "chaser_index": index, "behavior_class_id": _CLASS_IDS[behavior_class],
            "behavior_class": behavior_class,
            "enable_chase": 1 if behavior_class == "aggressive" else 0,
            "enable_random_movement": 0, "behavior_mode": None, "raw_color_rgba_json": None,
            "start_position_preset": None, "end_position_preset": None, "protocol_name": "p",
            "source_path": "stimulus", "source_kind": "test",
            "source_metadata_sha256": "c" * 64, "source_zarr_path": "/z", "extracted_utc": T0,
        }
        for run_id, classes in runs.items()
        for index, behavior_class in enumerate(classes)
    ])


def _seed(registry: Registry) -> None:
    # Legacy single-file recording, chaser protocol, species in provenance.
    _recording(registry, "legacy", protocol_name="RedScare", started_utc="2026-06-23T16-01-09Z")
    _dataset(registry, "legacy-a", "legacy", provenance={
        "species": "Danio rerio", "dpf_at_acquisition": 7, "line_strain": "AB", "subject_count": 1,
        "genotype": "AB",
    })
    _dataset(registry, "legacy-t", "legacy", zarr_use="training")
    _stream(registry, "legacy-a", "legacy", [
        {"output_kind": "full", "video_path": "cams/Cam1.mp4", "video_exists": 1,
         "files_json": json.dumps({"video": {"size_bytes": 7}})},
        {"output_kind": "crop", "video_path": "/abs/crop.mp4", "video_exists": 1},
    ])
    _stimulus(registry, "legacy-a", "legacy", "old", latest=False, modes=("SOLID_BLACK",))
    _stimulus(registry, "legacy-a", "legacy", "new", latest=True, modes=("CHASER",))
    _chasers(registry, "legacy-a", "legacy", {"old": ("aggressive",),
                                               "new": ("aggressive", "inert")})
    # Unified recording: clip collection, protocol without an assignment.
    _recording(registry, "unified", protocol_name="newproto", started_utc="2026-11-22T18:43:19Z")
    _dataset(registry, "unified-old", "unified", last_seen="2026-10-01T00:00:00Z",
             provenance={"species": "Danio rerio", "dpf_at_acquisition": 5, "subject_count": 1})
    _dataset(registry, "unified-a", "unified", provenance={
        "species": "Danionella cerebrum", "dpf_at_acquisition": 7, "subject_count": 1,
    })
    _stream(registry, "unified-a", "unified", [
        {"output_kind": "full", "contract_json": json.dumps({
            "recording_clip_index": "derived/recording_frame_index/recording_clip_index.json",
            "member_count": 4,
        })},
    ])
    # Two full streams: no single answer.
    _recording(registry, "twofull", protocol_name="phototaxis_a")
    _dataset(registry, "twofull-a", "twofull")
    _stream(registry, "twofull-a", "twofull", [
        {"output_kind": "full", "video_path": "a.mp4"},
        {"output_kind": "full", "video_path": "b.mp4"},
    ])
    # Source gone, only a recovered training zarr; no protocol.
    _recording(registry, "gone")
    _dataset(registry, "gone-a", "gone", status="missing")
    _dataset(registry, "gone-r", "gone", zarr_use="recovered_training",
             artifact_kind="recovered_training_derivative", zarr_origin="derived")
    registry.conn.commit()


def _rows(registry: Registry) -> dict[str, dict]:
    rows = [dict(row) for row in registry.conn.execute("SELECT * FROM recording_discovery;")]
    ids = [row["recording_id"] for row in rows]
    assert len(ids) == len(set(ids)), ids
    return {row["recording_id"]: row for row in rows}


def _assignment_file(tmp_path: Path, assignments: list[dict], *, status: str = "reviewed",
                     name: str = "assign.json", **extra) -> Path:
    payload = {
        "schema_id": protocol_assays.SCHEMA_ID, "vocabulary_id": "palette.assay_family.v1",
        "status": status, "assay_families": FAMILIES, "assignments": assignments, **extra,
    }
    if status == "reviewed":
        payload.setdefault("reviewed_by", "reviewer")
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


ASSIGN = [
    {"protocol_name": "RedScare", "assay_family": "chaser", "assay_role": "experimental"},
    {"protocol_name": "phototaxis_a", "assay_family": "phototaxis", "assay_role": "control",
     "note": "dim"},
]


# --- migration ---------------------------------------------------------------


def test_migration_085_is_latest_additive_and_creates_both_objects(tmp_path: Path) -> None:
    assert (85, "recording_discovery", "_migration_085_recording_discovery") in MIGRATION_METHODS
    assert 85 in ADDITIVE_MIGRATIONS
    assert LATEST_MIGRATION_VERSION >= 85
    registry = registry_from_empty_template(tmp_path / "r.sqlite")
    try:
        kinds = dict(registry.conn.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE name IN ('recording_discovery', 'protocol_assay_assignments');"
        ).fetchall())
        assert kinds == {"recording_discovery": "view", "protocol_assay_assignments": "table"}
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM protocol_assay_assignments;").fetchone()[0] == 0
    finally:
        registry.close()


def test_migration_085_upgrades_an_084_registry_without_touching_rows(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    registry = registry_from_empty_template(path)
    _seed(registry)
    before = {
        table: registry.conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
        for table in ("recordings", "datasets", "provenance", "acquisition_video_streams")
    }
    # Roll the registry back to 084: drop 085's objects and its version row.
    registry.conn.execute("DROP VIEW recording_discovery;")
    registry.conn.execute("DROP TABLE protocol_assay_assignments;")
    registry.conn.execute("DELETE FROM schema_version WHERE version >= 85;")
    registry.conn.execute("PRAGMA user_version = 84;")
    registry.conn.commit()
    registry.close()

    registry = Registry(path)
    try:
        assert registry.conn.execute("PRAGMA user_version;").fetchone()[0] == LATEST_MIGRATION_VERSION
        after = {
            table: registry.conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0]
            for table in before
        }
        assert after == before
        assert len(_rows(registry)) == 4
    finally:
        registry.close()


# --- view --------------------------------------------------------------------


def test_one_row_per_recording_with_subject_context_and_paths(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "r.sqlite")
    try:
        _seed(registry)
        rows = _rows(registry)
        assert set(rows) == {"legacy", "unified", "twofull", "gone"}

        legacy = rows["legacy"]
        assert legacy["source_available"] == 1
        assert legacy["acquisition_dataset_id"] == "legacy-a"
        assert (legacy["species"], legacy["dpf_at_acquisition"], legacy["line_strain"]) == (
            "Danio rerio", 7, "AB")
        assert legacy["started_utc_iso"] == "2026-06-23T16:01:09Z"
        assert legacy["recording_date"] == "2026-06-23"
        assert legacy["analysis_zarr_path"] == "/rec/legacy/zarr/legacy-a.zarr"
        assert legacy["training_zarr_path"] == "/rec/legacy/zarr/legacy-t.zarr"
        assert (legacy["training_zarr_use"], legacy["training_zarr_count"]) == ("training", 1)
        # Relative video path is joined to the recording folder; absolute is kept.
        assert legacy["full_video_path"] == "/rec/legacy/cams/Cam1.mp4"
        assert (legacy["full_video_exists"], legacy["full_video_bytes"]) == (1, 7)
        assert legacy["crop_video_path"] == "/abs/crop.mp4"
        assert legacy["full_clip_index_path"] is None

        unified = rows["unified"]
        # The newest analysis dataset is the acquisition dataset, not the older one.
        assert unified["acquisition_dataset_id"] == "unified-a"
        assert (unified["species"], unified["dpf_at_acquisition"]) == ("Danionella cerebrum", 7)
        assert unified["started_utc_iso"] == "2026-11-22T18:43:19Z"
        assert unified["full_video_path"] is None
        assert unified["full_clip_index_path"] == (
            "/rec/unified/derived/recording_frame_index/recording_clip_index.json")
        assert unified["full_clip_count"] == 4
        assert unified["crop_stream_rows"] == 0
        assert (unified["training_zarr_path"], unified["training_zarr_count"]) == (None, 0)

        twofull = rows["twofull"]
        assert twofull["full_stream_rows"] == 2
        assert twofull["full_video_path"] is None

        gone = rows["gone"]
        assert gone["source_available"] == 0
        assert gone["acquisition_dataset_id"] is None
        assert gone["species"] is None
        assert (gone["training_zarr_use"], gone["training_zarr_count"]) == ("recovered_training", 1)
    finally:
        registry.close()


def test_stimulus_evidence_reads_only_the_latest_run(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "r.sqlite")
    try:
        _seed(registry)
        rows = _rows(registry)
        legacy = rows["legacy"]
        assert legacy["stimulus_modes"] == "CHASER"
        assert (legacy["chaser_count"], legacy["aggressive_chaser_count"],
                legacy["inert_chaser_count"]) == (2, 1, 1)
        assert legacy["chaser_stimulus_recorded"] == 1
        unified = rows["unified"]
        assert (unified["stimulus_modes"], unified["chaser_count"],
                unified["chaser_stimulus_recorded"]) == (None, 0, 0)
    finally:
        registry.close()


def test_effective_fish_ids_come_from_recording_subjects_effective(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "r.sqlite")
    try:
        _seed(registry)
        for subject in ("fish-b", "fish-a"):
            registry.conn.execute(
                "INSERT INTO recording_subjects (recording_id, subject_id, dataset_id, species, "
                "created_utc, updated_utc) VALUES ('legacy', ?, 'legacy-a', 'Danio rerio', ?, ?);",
                (subject, T0, T0),
            )
        rows = _rows(registry)
        assert json.loads(rows["legacy"]["effective_subject_ids_json"]) == ["fish-a", "fish-b"]
        assert rows["legacy"]["fish_correction_count"] == 0
        assert rows["unified"]["effective_subject_ids_json"] is None
    finally:
        registry.close()


# --- assay assignments -------------------------------------------------------


def test_assay_family_assigned_unclassified_and_no_protocol(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    registry = registry_from_empty_template(path)
    _seed(registry)
    registry.close()

    apply_assignments(path, load_assignment_file(_assignment_file(tmp_path, ASSIGN)),
                      assigned_by="tester")
    registry = Registry(path)
    try:
        rows = _rows(registry)
        assert (rows["legacy"]["assay_family"], rows["legacy"]["assay_role"]) == (
            "chaser", "experimental")
        assert rows["legacy"]["assay_vocabulary_id"] == "palette.assay_family.v1"
        assert (rows["twofull"]["assay_family"], rows["twofull"]["assay_role"]) == (
            "phototaxis", "control")
        assert (rows["unified"]["assay_family"], rows["unified"]["assay_role"]) == (
            "unclassified", None)
        assert rows["gone"]["assay_family"] == "no_protocol"
        stored = registry.conn.execute(
            "SELECT * FROM protocol_assay_assignments WHERE protocol_name = 'phototaxis_a';"
        ).fetchone()
        assert stored["note"] == "dim"
        assert stored["assigned_by"] == "tester"
        assert stored["assignment_method"] == "reviewed_assignment_file"
        assert stored["source_sha256"] == hashlib.sha256(
            (tmp_path / "assign.json").read_bytes()).hexdigest()
    finally:
        registry.close()


def test_apply_replaces_the_whole_table_and_keeps_created_utc(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    registry = registry_from_empty_template(path)
    _seed(registry)
    registry.close()

    apply_assignments(path, load_assignment_file(_assignment_file(tmp_path, ASSIGN)),
                      assigned_by="tester")
    first = sqlite3.connect(path).execute(
        "SELECT created_utc FROM protocol_assay_assignments WHERE protocol_name = 'RedScare';"
    ).fetchone()[0]
    second_file = _assignment_file(tmp_path, ASSIGN[:1], name="second.json")
    apply_assignments(path, load_assignment_file(second_file), assigned_by="tester")

    registry = Registry(path)
    try:
        names = [row[0] for row in registry.conn.execute(
            "SELECT protocol_name FROM protocol_assay_assignments;")]
        assert names == ["RedScare"]
        assert registry.conn.execute(
            "SELECT created_utc FROM protocol_assay_assignments;").fetchone()[0] == first
        assert _rows(registry)["twofull"]["assay_family"] == "unclassified"
    finally:
        registry.close()


def test_table_refuses_reserved_family_and_unknown_role(tmp_path: Path) -> None:
    registry = registry_from_empty_template(tmp_path / "r.sqlite")
    try:
        for family, role in (("unclassified", "experimental"), ("chaser", "sham")):
            with pytest.raises(sqlite3.IntegrityError):
                registry.replace_protocol_assay_assignments(
                    [{"protocol_name": "p", "assay_family": family, "assay_role": role}],
                    vocabulary_id="v", assignment_method="m", assigned_by="b",
                    source_path="/f", source_sha256="0" * 64, assigned_at_utc=T0,
                )
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM protocol_assay_assignments;").fetchone()[0] == 0
    finally:
        registry.close()


def test_apply_refuses_a_draft_file(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    registry_from_empty_template(path).close()
    draft = load_assignment_file(_assignment_file(tmp_path, ASSIGN, status="draft_for_review"))
    with pytest.raises(RuntimeError, match="draft_for_review"):
        apply_assignments(path, draft, assigned_by="tester")


def test_apply_refuses_an_older_registry_and_does_not_migrate_it(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    registry = registry_from_empty_template(path)
    registry.conn.execute("PRAGMA user_version = 84;")
    registry.conn.commit()
    registry.close()
    reviewed = load_assignment_file(_assignment_file(tmp_path, ASSIGN))
    with pytest.raises(RuntimeError, match="schema is 84"):
        apply_assignments(path, reviewed, assigned_by="tester")
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version;").fetchone()[0] == 84
        assert conn.execute("SELECT COUNT(*) FROM protocol_assay_assignments;").fetchone()[0] == 0
    finally:
        conn.close()


def test_report_is_read_only_and_lists_unclassified(tmp_path: Path) -> None:
    path = tmp_path / "r.sqlite"
    registry = registry_from_empty_template(path)
    _seed(registry)
    registry.close()
    before = path.read_bytes()

    report = build_report(path, load_assignment_file(_assignment_file(tmp_path, ASSIGN)))
    assert path.read_bytes() == before
    assert [row["protocol_name"] for row in report["classified"]] == ["RedScare", "phototaxis_a"]
    assert report["unclassified"] == [{"protocol_name": "newproto", "recordings": 1}]
    assert report["applied_rows"] == 0
    assert report["applied_differs_from_file"] == ["RedScare", "phototaxis_a"]


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "r.sqlite"
    registry_from_empty_template(path).close()
    good = _assignment_file(tmp_path, ASSIGN)
    assert protocol_assays.main(["--registry", str(path), "--assignments", str(good)]) == 0
    bad = _assignment_file(tmp_path, ASSIGN + ASSIGN[:1], name="dup.json")
    assert protocol_assays.main(["--registry", str(path), "--assignments", str(bad)]) == 2
    draft = _assignment_file(tmp_path, ASSIGN, status="draft_for_review", name="draft.json")
    assert protocol_assays.main([
        "--registry", str(path), "--assignments", str(draft), "--apply", "--assigned-by", "x",
    ]) == 1
    assert protocol_assays.main([
        "--registry", str(path), "--assignments", str(good), "--apply",
    ]) == 2
    capsys.readouterr()


# --- assignment file validation ---------------------------------------------


@pytest.mark.parametrize(
    ("assignments", "extra", "message"),
    [
        (ASSIGN + ASSIGN[:1], {}, "assigned twice"),
        ([{"protocol_name": "p", "assay_family": "nope", "assay_role": "experimental"}], {},
         "not in assay_families"),
        ([{"protocol_name": "p", "assay_family": "chaser", "assay_role": "sham"}], {},
         "assay_role"),
        ([{"protocol_name": " p", "assay_family": "chaser", "assay_role": "experimental"}], {},
         "whitespace"),
        ([{"protocol_name": "p", "assay_family": "chaser", "assay_role": "experimental",
           "colour": "red"}], {}, "unknown keys"),
        (ASSIGN, {"assay_families": {"unclassified": "x"}}, "reserved"),
        (ASSIGN, {"extra_key": 1}, "Unknown top-level keys"),
    ],
)
def test_assignment_file_refusals(tmp_path: Path, assignments, extra, message) -> None:
    path = _assignment_file(tmp_path, assignments, **extra)
    with pytest.raises(AssignmentFileError, match=message):
        load_assignment_file(path)


def test_reviewed_file_needs_reviewed_by(tmp_path: Path) -> None:
    path = _assignment_file(tmp_path, ASSIGN, reviewed_by="")
    with pytest.raises(AssignmentFileError, match="reviewed_by"):
        load_assignment_file(path)


def test_shipped_assignment_file_is_valid() -> None:
    shipped = load_assignment_file(protocol_assays.DEFAULT_ASSIGNMENTS_PATH)
    assert shipped.vocabulary_id == "palette.assay_family.v1"
    assert shipped.assignments
