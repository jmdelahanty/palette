"""Registering a recording that ``import-external`` wrote.

docs/design/2026-12-24-external-orange-intake, rollout step 4b. Every store is
the real ``import_external`` output for the step 3 fixture folder (placeholder
video bytes, the probe and the chroma measurement supplied by the test), under
``tmp_path``. Every registry is under ``tmp_path``; the canonical registry path
is replaced by a path under ``tmp_path`` for the whole file, so nothing here
looks at the lab's registry or its recording store.

What a sealed-route recording gets from the same code is pinned separately in
``test_registry_sealed_route_registration_preservation.py``.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace

import pytest
import zarr

from fisheye.intake import __main__ as intake_cli
from fisheye.intake import register_external, registration
from fisheye.intake.outcomes import EXIT_DONE, EXIT_REFUSED, IntakeRefused
from fisheye.registry import prune_stale_datasets
from fisheye.registry.db import (
    DatasetMetadata,
    Registry,
    _extract_acquisition,
    _extract_recording_context,
    _extract_session_context,
)
from fisheye.registry.reconcile_sweep import reconcile_roots
from fisheye.registry.recording_identity_authority import (
    RecordingIdentityAuthorityError,
    RecordingIdentityProjectionConflict,
    _preflight_intake_class,
    _verify_live_import_receipt,
    collect_regular_source_recording_identity,
    import_intake_class,
    load_verified_recording_import_receipt,
    verify_external_recording_import,
)
from fisheye.registry.recording_intake_class import (
    EXTERNAL_RECORDING_CONTEXT_FIELDS,
    registered_intake_class,
)
from fisheye.shared.intake_class import INTAKE_CLASS_EXTERNAL, INTAKE_CLASS_SEALED
from fisheye.shared.recording_import_receipt import (
    EXTERNAL_RECORDING_IMPORT_PRODUCER_ID,
    RecordingImportReceipt,
    publish_recording_import_receipt,
    recording_import_receipt_paths,
)
from fisheye.utils import registry_rescan
from tests.unit.fisheye.test_fisheye_intake import HOST, _stub_checkout, _writer
from tests.unit.fisheye.test_intake_external_import import (
    OTHER_SERIAL,
    _folder,
    _one,
    _run,
)
from tests.unit.fisheye.test_intake_external_inspect import SERIAL, _rows, _write_table
from tests.unit.fisheye.test_recording_import_authority_integration import (
    _publish_current_import,
)

# The ``recordings`` columns that hold a fact the other Orange did not record.
UNKNOWN_RECORDING_FACTS = (
    "started_utc", "rig_id", "arena_id", "canvas_name", "protocol_name", "dish_design",
    "dish_design_correction_id", "context_source", "recording_context_schema_version",
    "recording_intent", "data_origin",
)
# The same facts as the two views show them, and what else the views show
# about camera settings and the subject.
UNKNOWN_OVERVIEW_FACTS = (
    "started_utc", "rig_id", "arena_id", "canvas_name", "protocol_name", "dish_design",
    "context_source", "recording_context_schema_version", "recording_intent", "data_origin",
    "exposure", "exposure_unit", "gain", "frame_rate", "pixel_format", "binning", "adc",
    "camera_model", "camera_serial",
)
UNKNOWN_DISCOVERY_FACTS = (
    "started_utc", "recording_date", "rig_id", "arena_id", "canvas_name", "protocol_name",
    "dish_design", "dish_id", "cross_id", "subject_id", "subject_ids_json", "species",
    "genotype", "line_strain", "sex", "dpf_at_acquisition", "subject_count",
)
# What a test plants: a value for every fact the producer did not record.
PLANTED_ROOT_ATTRS = {
    "session_start_iso8601_utc": "2026-11-11T18:05:57Z",
    "started_utc": "2026-11-11T18:05:57Z",
    "rig_id": "omnifin0",
    "arena_id": "arena-3",
    "canvas_name": "shadow",
    "protocol_name": "phototaxis_v2",
    "dish_design": "palm2",
    "context_source": "orange_recording_context",
    "recording_context_schema_version": 2,
    "recording_intent": "stimulus",
    "data_origin": "acquired",
}
PLANTED_CAMERA = {
    "exposure": 2000.0, "gain": 4.0, "frame_rate": 30.0, "pixel_format": "Mono8",
    "binning": "2", "adc": "10", "device_model_name": "planted camera",
    "device_serial_number": "999",
}
PLANTED_SUBJECT = {
    "fish_ids": ["planted-fish-7"], "species": "Danio rerio", "genotype": "nacre",
    "sex": "unknown", "dpf_at_acquisition": 6, "dish": {"dish_id": "planted-dish-9"},
    "cross": {"cross_id": "planted-cross-1", "line_strain": "AB"},
}


@pytest.fixture(autouse=True)
def clean_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_checkout(monkeypatch)


@pytest.fixture(autouse=True)
def canonical_registry_under_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No test stats or names the lab's registry: the canonical path is a tmp path."""

    canonical = tmp_path / "canonical" / "palette_registry.sqlite"
    monkeypatch.setattr(registration, "CANONICAL_REGISTRY", canonical)
    return canonical


# ---------------------------------------------------------------- helpers


def _imported(tmp_path: Path, **folder_options) -> dict:
    return _one(_run(tmp_path, _folder(tmp_path, **folder_options)))


def _receipt(zarr_path: Path | str) -> RecordingImportReceipt:
    (path,) = recording_import_receipt_paths(Path(zarr_path))
    return RecordingImportReceipt.from_path(path)


def _sync(registry: Registry, recording: dict, *, first: bool = True) -> str:
    """The call the gateway makes for one recording."""

    zarr_path = Path(recording["zarr_path"])
    return registry.synchronize_recording_import(
        zarr_path=zarr_path, receipt=_receipt(zarr_path) if first else None, decided_by="pytest"
    )


def _row(registry: Registry, recording_id: str) -> dict | None:
    row = registry.conn.execute(
        "SELECT * FROM recordings WHERE recording_id = ?;", (recording_id,)
    ).fetchone()
    return None if row is None else dict(row)


def _view(registry: Registry, view: str, recording_id: str) -> dict:
    (row,) = registry.conn.execute(
        f"SELECT * FROM {view} WHERE recording_id = ?;", (recording_id,)
    ).fetchall()
    return dict(row)


def _assert_unknown_facts_are_null(registry: Registry, recording_id: str) -> None:
    row = _row(registry, recording_id)
    assert {name: row[name] for name in UNKNOWN_RECORDING_FACTS} == dict.fromkeys(
        UNKNOWN_RECORDING_FACTS
    )
    overview = _view(registry, "recording_overview", recording_id)
    assert {name: overview[name] for name in UNKNOWN_OVERVIEW_FACTS} == dict.fromkeys(
        UNKNOWN_OVERVIEW_FACTS
    )
    discovery = _view(registry, "recording_discovery", recording_id)
    assert {name: discovery[name] for name in UNKNOWN_DISCOVERY_FACTS} == dict.fromkeys(
        UNKNOWN_DISCOVERY_FACTS
    )
    assert discovery["subject_identity_status"] == "missing"
    for shown in (overview, discovery):
        assert shown["intake_class"] == INTAKE_CLASS_EXTERNAL
        assert shown["intake_class_label"] == INTAKE_CLASS_EXTERNAL


def _plant_in_store(recording: dict, *, root_attrs=None, analysis_metadata=None) -> None:
    """Write values into the published store and consolidate it again.

    The store's metadata files are writable by whoever owns the store; the
    import receipt binds the ``external_intake`` record, not every attribute.
    Consolidating again makes the store pass verification, so the planted
    values reach the registry's extractor.
    """

    root = zarr.open_group(recording["zarr_path"], mode="r+", use_consolidated=False)
    root.attrs.update(root_attrs or {})
    if analysis_metadata:
        root.require_group("analysis_metadata").attrs.update(analysis_metadata)
    zarr.consolidate_metadata(recording["zarr_path"])


def _derived_store(tmp_path: Path, recording: dict, name: str, **attrs) -> Path:
    """Another Zarr that names the external recording as its recording."""

    path = tmp_path / "derived" / name
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update(
        {
            "recording_id": recording["recording_id"],
            "session_uuid": recording["session_uuid"],
            "recording_name": Path(recording["recording_dir"]).name,
            "recording_type": "behavior",
            "zarr_use": "analysis",
            **attrs,
        }
    )
    return path


def _backups(registry_path: Path) -> list[Path]:
    """The gateway's backups of one registry: one file per publication."""

    folder = registry_path.parent / ".palette-registry-backups"
    return sorted(folder.iterdir()) if folder.exists() else []


def _registry_file(tmp_path: Path) -> Path:
    path = tmp_path / "registry" / "registry.sqlite"
    path.parent.mkdir(exist_ok=True)
    Registry(path).close()
    return path


def _extracted(recording: dict) -> dict:
    zarr_path = Path(recording["zarr_path"])
    root = zarr.open_group(str(zarr_path), mode="r", zarr_format=3, use_consolidated=False)
    metadata = DatasetMetadata(
        dataset_id="dataset", session_uuid=recording["session_uuid"],
        recording_id=recording["recording_id"], zarr_use="analysis", zarr_purpose="analysis",
        source_layout=None, source_frame_index_path=None,
        source_recording_frame_index_path=None, source_frame_index_schema=None,
    )
    return _extract_recording_context(
        root, zarr_path, metadata, context=_extract_session_context(root),
        acquisition=_extract_acquisition(root), protocol_name="planted_protocol",
    )


# ------------------------------------------- A: the class is written once


def test_an_external_import_is_registered_with_the_external_class(tmp_path) -> None:
    recording = _imported(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        row = _row(registry, recording["recording_id"])
        assert row["intake_class"] == INTAKE_CLASS_EXTERNAL
        assert row["session_uuid"] == recording["session_uuid"]
        assert row["camera_id"] == SERIAL
        assert row["recording_path"] == recording["recording_dir"]
        # The route's default, recorded as a default (design section 3).
        assert (row["recording_type"], row["recording_subtype"], row["behavior_mode"]) == (
            "behavior", "free", "free",
        )
        _assert_unknown_facts_are_null(registry, recording["recording_id"])

        # A refresh and a replay of the same receipt write the same row.
        stable = {key: value for key, value in row.items() if key != "updated_utc"}
        _sync(registry, recording, first=False)
        _sync(registry, recording)
        again = _row(registry, recording["recording_id"])
        assert {key: value for key, value in again.items() if key != "updated_utc"} == stable
    finally:
        registry.close()


def test_the_views_show_where_the_video_of_an_external_recording_is(tmp_path) -> None:
    """The stream is declared as the full-frame one, so the views can find it.

    Without ``output_kind`` the stream row is written and both views skip it:
    a registered external recording then reads as having no video.
    """

    recording = _imported(tmp_path)
    video = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4"
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        (stream,) = registry.conn.execute(
            "SELECT s.* FROM acquisition_video_streams s JOIN datasets d USING (dataset_id) "
            "WHERE d.recording_id = ?;",
            (recording["recording_id"],),
        ).fetchall()
        assert (stream["stream_key"], stream["output_kind"]) == ("full", "full")
        assert (stream["video_path"], stream["video_exists"]) == (f"cams/Cam{SERIAL}.mp4", 1)

        discovery = _view(registry, "recording_discovery", recording["recording_id"])
        assert discovery["full_stream_rows"] == 1
        assert discovery["full_video_path"] == str(video)
        assert discovery["full_video_exists"] == 1
        assert discovery["full_video_bytes"] == video.stat().st_size
        assert discovery["crop_stream_rows"] == 0 and discovery["crop_video_path"] is None

        # No recorder summary exists for this producer: the encoder row is
        # counted and states nothing.
        overview = _view(registry, "recording_overview", recording["recording_id"])
        assert overview["full_encoder_rows"] == 1
        assert overview["full_encoder_summaries_read"] == 0
        assert overview["crop_encoder_rows"] == 0
        _assert_unknown_facts_are_null(registry, recording["recording_id"])
    finally:
        registry.close()


def test_a_second_registration_of_the_same_recording_under_another_class_aborts(
    tmp_path,
) -> None:
    """A row that already holds another class is not registered as external,
    and a registered external recording is not registered again as a sealed
    one (which carries no class)."""

    recording = _imported(tmp_path)
    recording_id = recording["recording_id"]
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.conn.execute(
            "INSERT INTO recordings(recording_id, session_uuid, intake_class) VALUES (?, ?, ?);",
            (recording_id, recording["session_uuid"], INTAKE_CLASS_SEALED),
        )
        registry.conn.commit()
        before = _row(registry, recording_id)
        with pytest.raises(
            RecordingIdentityProjectionConflict,
            match="is registered with intake class 'sealed_transfer_v2'.*written once",
        ):
            _sync(registry, recording)
        assert _row(registry, recording_id) == before
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM recording_identity_current;"
        ).fetchone()[0] == 0
    finally:
        registry.close()

    registry = Registry(tmp_path / "second.sqlite")
    try:
        _sync(registry, recording)
        stored = registry.conn.execute(
            "SELECT * FROM recordings WHERE recording_id = ?;", (recording_id,)
        ).fetchone()
        with pytest.raises(
            RecordingIdentityProjectionConflict,
            match="is registered with intake class 'external_unsealed_v1'.*None means a sealed",
        ):
            _preflight_intake_class(stored, recording_id=recording_id, intake_class=None)
        # The trigger of migration 088 is still behind the lookup.
        with pytest.raises(sqlite3.IntegrityError, match="intake_class"):
            registry.conn.execute(
                "UPDATE recordings SET intake_class = ? WHERE recording_id = ?;",
                (INTAKE_CLASS_SEALED, recording_id),
            )
        registry.conn.rollback()
        assert _row(registry, recording_id)["intake_class"] == INTAKE_CLASS_EXTERNAL
    finally:
        registry.close()


def test_an_external_import_is_refused_when_its_recording_already_has_a_row(tmp_path) -> None:
    """The class is written only when the row is created.

    A row that exists under the recording id before its import is registered
    was made by another store, and is never given the class.
    """

    recording = _imported(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.conn.execute(
            "INSERT INTO recordings(recording_id, session_uuid) VALUES (?, ?);",
            (recording["recording_id"], recording["session_uuid"]),
        )
        registry.conn.commit()
        before = _everything_but(registry)
        with pytest.raises(
            RecordingIdentityProjectionConflict,
            match="already has a registry row without an intake class",
        ):
            _sync(registry, recording)
        assert _everything_but(registry) == before
        assert _row(registry, recording["recording_id"])["intake_class"] is None
    finally:
        registry.close()


def _training_store_beside(recording: dict) -> Path:
    """A training Zarr in the recording's own Zarr folder that names it and
    states a protocol, a rig, camera settings and a subject, and no class."""

    folder = Path(recording["zarr_path"]).parent
    name = Path(recording["recording_dir"]).name
    path = folder / f"{name}_training.zarr"
    mode = folder.stat().st_mode & 0o777
    folder.chmod(mode | 0o200)
    try:
        root = zarr.open_group(str(path), mode="w", zarr_format=3)
        root.attrs.update(
            {
                "recording_id": recording["recording_id"],
                "session_uuid": recording["session_uuid"],
                "recording_name": name,
                "recording_type": "behavior",
                "zarr_use": "training",
                "camera_id": SERIAL,
                **PLANTED_ROOT_ATTRS,
            }
        )
        root.require_group("analysis_metadata").attrs.update(
            {
                "session_context": json.dumps(PLANTED_ROOT_ATTRS),
                "camera_metadata": json.dumps(PLANTED_CAMERA),
                "zebrobot_snapshot": json.dumps(PLANTED_SUBJECT),
            }
        )
    finally:
        folder.chmod(mode)
    return path


def test_a_store_scanned_before_the_registration_cannot_give_an_external_recording_a_subject(
    tmp_path,
) -> None:
    """Found in review: the scan made the row, with a subject, and the
    registration then gave that row the external class and kept the subject."""

    recording = _imported(tmp_path)
    recording_id = recording["recording_id"]
    derived = _training_store_beside(recording)
    registry_path = _registry_file(tmp_path)
    registry = Registry(registry_path)
    try:
        assert registry.scan_zarr(derived) is not None
        registry.conn.commit()
        # The scan is what the lab route does for a store without a class:
        # it made the row and projected what the store states.
        planted = _view(registry, "recording_discovery", recording_id)
        assert planted["subject_id"] == "planted-fish-7"
        assert planted["intake_class_label"] == "not_recorded"
        before = _everything_but(registry)
    finally:
        registry.close()

    bytes_before = registry_path.read_bytes()
    with pytest.raises(
        IntakeRefused, match="already has a registry row without an intake class"
    ) as caught:
        register_external([recording["zarr_path"]], writer=_writer(tmp_path, registry_path))
    assert caught.value.code == "external_registration_refused"
    assert registry_path.read_bytes() == bytes_before

    registry = Registry(registry_path)
    try:
        assert _everything_but(registry) == before
        # Nothing under this id reads as an external recording.
        after = _view(registry, "recording_discovery", recording_id)
        assert after["intake_class_label"] == "not_recorded"
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM recordings WHERE intake_class IS NOT NULL;"
        ).fetchone()[0] == 0
    finally:
        registry.close()


def test_a_sealed_recording_with_an_identity_never_gains_a_class(tmp_path, monkeypatch) -> None:
    plan, receipt = _publish_current_import(tmp_path, monkeypatch)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.synchronize_recording_import(
            zarr_path=plan.zarr_path, receipt=receipt, decided_by="pytest"
        )
        stored = registry.conn.execute(
            "SELECT * FROM recordings WHERE recording_id = 'recording-a';"
        ).fetchone()
        assert stored["intake_class"] is None
        with pytest.raises(
            RecordingIdentityProjectionConflict,
            match="already has a registry row without an intake class",
        ):
            _preflight_intake_class(
                stored, recording_id="recording-a", intake_class=INTAKE_CLASS_EXTERNAL
            )
        # The same row and a sealed import: nothing to refuse.
        _preflight_intake_class(stored, recording_id="recording-a", intake_class=None)
    finally:
        registry.close()


# ------------------------------------ B: a sync compares the root and the row


@pytest.mark.parametrize("root_class", [None, INTAKE_CLASS_SEALED], ids=["lost", "changed"])
def test_a_sync_of_an_external_store_whose_root_lost_the_class_aborts(
    tmp_path, root_class
) -> None:
    recording = _imported(tmp_path)
    recording_id = recording["recording_id"]
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        before = _row(registry, recording_id)

        root = zarr.open_group(recording["zarr_path"], mode="r+", use_consolidated=False)
        if root_class is None:
            del root.attrs["intake_class"]
        else:
            root.attrs["intake_class"] = root_class
        zarr.consolidate_metadata(recording["zarr_path"])

        # The whole sync stops at verification, before anything is written.
        with pytest.raises(
            RecordingIdentityAuthorityError,
            match="intake_class differs between the record, the root and the manifest",
        ):
            _sync(registry, recording, first=False)
        assert _row(registry, recording_id) == before

        # The mirror itself compares the row with the root, with its own
        # message: this is what stops the write if verification is ever
        # changed to let such a root through.
        context = dict(_extracted(recording))
        assert context.get("intake_class") == root_class
        with pytest.raises(
            RecordingIdentityAuthorityError,
            match=(
                "recordings.intake_class of .* is 'external_unsealed_v1' and the store root "
                f"at .* now states intake_class={root_class!r}.*nothing was written"
            ),
        ):
            registry._update_current_source_recording_metadata(
                recording_id=recording_id,
                session_uuid=recording["session_uuid"],
                recording_path=Path(recording["recording_dir"]),
                camera_id=SERIAL,
                context=context,
            )
        assert _row(registry, recording_id) == before
    finally:
        registry.close()


def test_a_sync_stops_when_the_verified_import_and_the_row_disagree_on_the_class(
    tmp_path,
) -> None:
    """The row's class is compared with the class of the verified import
    (claim and receipt) before a sync projects anything. A row whose class was
    removed behind the authority (here with the trigger dropped) stops the
    sync; nothing is written."""

    recording = _imported(tmp_path)
    recording_id = recording["recording_id"]
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        registry.conn.execute("DROP TRIGGER recordings_reject_intake_class_change;")
        registry.conn.execute(
            "UPDATE recordings SET intake_class = NULL WHERE recording_id = ?;", (recording_id,)
        )
        registry.conn.commit()
        before = _row(registry, recording_id)
        with pytest.raises(
            RecordingIdentityAuthorityError,
            match="is None and its verified import is of class 'external_unsealed_v1'",
        ):
            _sync(registry, recording, first=False)
        assert _row(registry, recording_id) == before
    finally:
        registry.close()


def test_the_acquisition_fields_closed_for_an_external_recording_cover_the_camera_settings(
) -> None:
    from fisheye.registry.extractors.snapshot_camera import camera_provenance_fields
    from fisheye.registry.recording_intake_class import EXTERNAL_UNRECORDED_ACQUISITION_FIELDS

    assert set(EXTERNAL_UNRECORDED_ACQUISITION_FIELDS) == {
        *camera_provenance_fields({}), "dish_design",
    }


# ------------------------------- C: unknown facts stay NULL, whatever is planted


def test_the_extractor_returns_only_profile_known_fields_for_an_external_root(tmp_path) -> None:
    recording = _imported(tmp_path)
    plain = _extracted(recording)
    assert plain["intake_class"] == INTAKE_CLASS_EXTERNAL
    assert {name for name, value in plain.items() if value is not None} <= set(
        EXTERNAL_RECORDING_CONTEXT_FIELDS
    )

    manifest_path = Path(recording["recording_dir"]) / "recording_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "rig_id": "manifest-rig", "arena_id": "m-3"}))
    _plant_in_store(
        recording,
        root_attrs=PLANTED_ROOT_ATTRS,
        analysis_metadata={
            "session_context": json.dumps({"rig_id": "context-rig", "canvas_name": "context"}),
        },
    )
    planted = _extracted(recording)
    assert planted == plain
    assert {planted[name] for name in UNKNOWN_RECORDING_FACTS} == {None}


def test_values_planted_on_the_root_read_as_null_in_the_registry(tmp_path) -> None:
    recording = _imported(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        _plant_in_store(
            recording,
            root_attrs=PLANTED_ROOT_ATTRS,
            analysis_metadata={
                "session_context": json.dumps(PLANTED_ROOT_ATTRS),
                "camera_metadata": json.dumps(PLANTED_CAMERA),
                "zebrobot_snapshot": json.dumps(PLANTED_SUBJECT),
            },
        )
        # The planted store still verifies, so the sync reaches the extractor.
        _sync(registry, recording, first=False)
        _assert_unknown_facts_are_null(registry, recording["recording_id"])
        assert registry.conn.execute("SELECT COUNT(*) FROM recording_subjects;").fetchone()[0] == 0
        provenance = dict(registry.conn.execute("SELECT * FROM provenance;").fetchone())
        for name in (
            "rig_id", "arena_id", "canvas_name", "protocol_name", "dish_design", "dish_id",
            "fish_id", "species", "genotype", "exposure", "gain", "frame_rate", "pixel_format",
            "camera_model", "camera_serial", "camera_metadata_json",
        ):
            assert provenance[name] is None, name
    finally:
        registry.close()


def test_values_planted_in_a_provenance_row_read_as_null_in_the_views(tmp_path) -> None:
    """The views of migration 088 take rig, arena, canvas, protocol and dish of
    an external recording from its ``recordings`` row only, so a provenance
    row cannot supply them."""

    recording = _imported(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        registry.conn.execute(
            """
            UPDATE provenance
            SET rig_id = 'planted-rig', arena_id = 'planted-arena', canvas_name = 'planted',
                protocol_name = 'planted_protocol', dish_design = 'palm2', dish_id = 'd-1',
                fish_id = 'f-1', species = 'Danio rerio', genotype = 'nacre';
            """
        )
        registry.conn.commit()
        for view, names in (
            ("recording_overview", ("rig_id", "arena_id", "canvas_name", "protocol_name",
                                    "dish_design")),
            ("recording_discovery", ("rig_id", "arena_id", "canvas_name", "protocol_name",
                                     "dish_design", "dish_id", "subject_id", "species",
                                     "genotype")),
        ):
            shown = _view(registry, view, recording["recording_id"])
            assert {name: shown[name] for name in names} == dict.fromkeys(names), view
        # The next sync writes the provenance row from the store again.
        _sync(registry, recording, first=False)
        _assert_unknown_facts_are_null(registry, recording["recording_id"])
    finally:
        registry.close()


def test_a_camera_setting_written_straight_into_provenance_is_shown_until_the_next_sync(
    tmp_path,
) -> None:
    """A known limit, pinned so that it is not mistaken for a guarantee: the
    ``recording_overview`` view of migration 088 takes camera settings from
    the acquisition dataset's provenance row for every class. Step 4b stops
    every sync from writing them for an external recording, but a value put
    into the table with SQL is shown until the store is synced again. Closing
    that in the view needs a migration."""

    recording = _imported(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        registry.conn.execute("UPDATE provenance SET exposure = 2000.0, camera_model = 'planted';")
        registry.conn.commit()
        shown = _view(registry, "recording_overview", recording["recording_id"])
        assert (shown["exposure"], shown["camera_model"]) == (2000.0, "planted")
        _sync(registry, recording, first=False)
        _assert_unknown_facts_are_null(registry, recording["recording_id"])
    finally:
        registry.close()


def test_a_derived_store_with_planted_values_changes_nothing_of_the_external_recording(
    tmp_path,
) -> None:
    recording = _imported(tmp_path)
    recording_id = recording["recording_id"]
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        before = _row(registry, recording_id)
        derived = _derived_store(tmp_path, recording, "planted_analysis.zarr", **PLANTED_ROOT_ATTRS)
        root = zarr.open_group(str(derived), mode="r+", use_consolidated=False)
        root.require_group("analysis_metadata").attrs.update(
            {
                "session_context": json.dumps(PLANTED_ROOT_ATTRS),
                "camera_metadata": json.dumps(PLANTED_CAMERA),
                "zebrobot_snapshot": json.dumps(PLANTED_SUBJECT),
            }
        )
        dataset_id = registry.scan_zarr(derived)
        assert dataset_id is not None
        assert registry.conn.execute("SELECT COUNT(*) FROM datasets;").fetchone()[0] == 2

        assert _row(registry, recording_id) == before
        _assert_unknown_facts_are_null(registry, recording_id)
        assert registry.conn.execute("SELECT COUNT(*) FROM recording_subjects;").fetchone()[0] == 0
        derived_provenance = dict(
            registry.conn.execute(
                "SELECT * FROM provenance WHERE dataset_id = ?;", (dataset_id,)
            ).fetchone()
        )
        for name in ("rig_id", "arena_id", "canvas_name", "protocol_name", "dish_design",
                     "exposure", "gain", "camera_model", "camera_serial", "fish_id", "species"):
            assert derived_provenance[name] is None, name
    finally:
        registry.close()


def test_a_derived_store_that_is_refused_does_not_stop_a_scan_of_the_other_stores(
    tmp_path,
) -> None:
    """A derived store that names the external recording under another session
    id is refused by the verified-source rule. Both maintained scan loops
    record that refusal for the one store and go on to the next."""

    recording = _imported(tmp_path)
    recording_id = recording["recording_id"]
    registry_path = tmp_path / "registry.sqlite"
    registry = Registry(registry_path)
    try:
        _sync(registry, recording)
        before = _row(registry, recording_id)
        refused = _derived_store(
            tmp_path, recording, "a_refused_analysis.zarr", session_uuid="another-session",
            **PLANTED_ROOT_ATTRS,
        )
        other = tmp_path / "derived" / "z_other_analysis.zarr"
        zarr.open_group(str(other), mode="w", zarr_format=3).attrs.update(
            {"session_uuid": "unrelated-session", "recording_id": "unrelated-recording",
             "recording_name": "unrelated", "recording_type": "behavior"}
        )
        with pytest.raises(RecordingIdentityAuthorityError, match="bound to a verified"):
            registry.scan_zarr(refused)

        report = reconcile_roots(registry, [tmp_path / "derived"], apply=True)
        by_name = {Path(row["path"]).name: row for row in report["stores"]}
        assert by_name[refused.name]["applied"] is False
        assert "bound to a verified source import" in by_name[refused.name]["error"]
        assert by_name[other.name]["applied"] is True
        assert _row(registry, "unrelated-recording") is not None
        assert _row(registry, recording_id) == before
    finally:
        registry.close()

    code, result = registry_rescan._rescan_registry(
        registry_path=registry_path, roots=[tmp_path / "derived"], recursive=True,
        fail_on_error=False, reconcile_step_status=False,
    )
    assert [Path(error["zarr_path"]).name for error in result["errors"]] == [refused.name]
    assert [Path(item["zarr_path"]).name for item in result["updated"]] == [other.name]
    registry = Registry(registry_path)
    try:
        assert _row(registry, recording_id) == before
    finally:
        registry.close()


def _lab_store_without_identity(tmp_path: Path) -> Path:
    """A lab store of the kind registered before identities existed."""

    path = tmp_path / "lab" / "lab_recording_analysis.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.attrs.update(
        {
            "recording_id": "lab-recording", "session_uuid": "lab-session",
            "recording_name": "lab_recording", "recording_type": "behavior",
            "zarr_use": "analysis", **PLANTED_ROOT_ATTRS,
        }
    )
    root.require_group("analysis_metadata").attrs.update(
        {
            "session_context": json.dumps(PLANTED_ROOT_ATTRS),
            "camera_metadata": json.dumps(PLANTED_CAMERA),
            "zebrobot_snapshot": json.dumps(PLANTED_SUBJECT),
        }
    )
    return path


def _everything_but(registry: Registry, *skipped: str) -> dict[str, list[tuple]]:
    """Every row of every table, to compare a registry before and after."""

    tables = [
        row[0]
        for row in registry.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
        )
    ]
    return {
        table: [tuple(row) for row in registry.conn.execute(f'SELECT * FROM "{table}";')]
        for table in sorted(tables)
        if table not in skipped
    }


def test_a_lab_store_whose_root_gains_the_external_class_is_refused_and_keeps_its_rows(
    tmp_path,
) -> None:
    """The row decides, never the root. Before this rule the scan emptied the
    protocol, subject, session context and camera fields of the lab recording
    and replaced its fish resolutions with nothing."""

    store = _lab_store_without_identity(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        dataset_id = registry.scan_zarr(store)
        assert _row(registry, "lab-recording")["intake_class"] is None
        provenance = dict(
            registry.conn.execute(
                "SELECT * FROM provenance WHERE dataset_id = ?;", (dataset_id,)
            ).fetchone()
        )
        # The store carries what an external recording never has.
        assert _row(registry, "lab-recording")["protocol_name"] == "phototaxis_v2"
        assert provenance["species"] == "Danio rerio"
        assert provenance["exposure"] == 2000.0
        assert registry.conn.execute("SELECT COUNT(*) FROM recording_subjects;").fetchone()[0] == 1
        before = _everything_but(registry)

        root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
        root.attrs["intake_class"] = INTAKE_CLASS_EXTERNAL
        with pytest.raises(
            RecordingIdentityAuthorityError,
            match="recordings.intake_class of lab-recording is None",
        ):
            registry.scan_zarr(store)
        assert _everything_but(registry) == before

        report = reconcile_roots(registry, [tmp_path / "lab"], apply=True)
        (entry,) = report["stores"]
        assert entry["applied"] is False and "register-external" in entry["error"]
        assert _everything_but(registry) == before
    finally:
        registry.close()


def test_a_derived_store_of_a_sealed_recording_that_claims_the_external_class_is_refused(
    tmp_path, monkeypatch
) -> None:
    plan, receipt = _publish_current_import(tmp_path, monkeypatch)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.synchronize_recording_import(
            zarr_path=plan.zarr_path, receipt=receipt, decided_by="pytest"
        )
        stored = _row(registry, "recording-a")
        assert stored["intake_class"] is None
        derived = tmp_path / "derived" / "claims_external_analysis.zarr"
        zarr.open_group(str(derived), mode="w", zarr_format=3).attrs.update(
            {
                "recording_id": "recording-a", "session_uuid": stored["session_uuid"],
                "recording_name": "recording-a", "recording_type": "behavior",
                "zarr_use": "analysis", "intake_class": INTAKE_CLASS_EXTERNAL,
            }
        )
        before = _everything_but(registry)
        with pytest.raises(
            RecordingIdentityAuthorityError,
            match="recordings.intake_class of recording-a is None",
        ):
            registry.scan_zarr(derived)
        assert _everything_but(registry) == before
    finally:
        registry.close()


def test_a_store_that_claims_the_external_class_and_names_no_recording_is_refused(
    tmp_path,
) -> None:
    store = tmp_path / "loose" / "loose_analysis.zarr"
    zarr.open_group(str(store), mode="w", zarr_format=3).attrs.update(
        {
            "recording_id": "never-registered", "session_uuid": "never-registered-session",
            "recording_name": "never_registered", "recording_type": "behavior",
            "zarr_use": "analysis", "intake_class": INTAKE_CLASS_EXTERNAL,
        }
    )
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        before = _everything_but(registry)
        with pytest.raises(
            RecordingIdentityAuthorityError, match="it names no registered recording"
        ):
            registry.scan_zarr(store)
        assert _everything_but(registry) == before
        assert _row(registry, "never-registered") is None
    finally:
        registry.close()


# ------------------------------------------- D: the verifier and the route


def test_the_route_is_read_from_the_claim_and_the_receipt_together() -> None:
    def claim(minted: bool):
        return SimpleNamespace(
            identity=SimpleNamespace(session_id_minting=object() if minted else None)
        )

    external_receipt = SimpleNamespace(producer_id=EXTERNAL_RECORDING_IMPORT_PRODUCER_ID)
    lab_receipt = SimpleNamespace(
        producer_id="fisheye.utils.import_recording_analysis.process_recording_import"
    )
    assert import_intake_class(claim(True), external_receipt) == INTAKE_CLASS_EXTERNAL
    assert import_intake_class(claim(False), lab_receipt) is None
    with pytest.raises(RecordingIdentityProjectionConflict, match="neither an external import"):
        import_intake_class(claim(True), lab_receipt)
    with pytest.raises(RecordingIdentityProjectionConflict, match="neither an external import"):
        import_intake_class(claim(False), external_receipt)


def test_an_external_store_with_a_receipt_of_the_lab_producer_is_not_external(tmp_path) -> None:
    """The store's root, record and claim all say external; the receipt was
    issued under the lab importer's producer id. It is refused, not registered
    under either class."""

    recording = _imported(tmp_path)
    zarr_path = Path(recording["zarr_path"])
    receipt = _receipt(zarr_path)
    fields = {
        field.name: getattr(receipt, field.name)
        for field in dataclasses.fields(receipt)
        if field.name != "receipt_sha256"
    }
    fields["producer_id"] = "fisheye.utils.import_recording_analysis.process_recording_import"
    lab_receipt = RecordingImportReceipt.create(**fields)
    # Published beside the external one, so it is a receipt of this store.
    publish_recording_import_receipt(zarr_path, lab_receipt)
    evidence = collect_regular_source_recording_identity(zarr_path)
    with pytest.raises(RecordingIdentityProjectionConflict, match="neither an external import"):
        _verify_live_import_receipt(
            resolved_path=zarr_path.resolve(), evidence=evidence, receipt=lab_receipt
        )
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(RecordingIdentityProjectionConflict, match="neither an external"):
            registry.synchronize_recording_import(
                zarr_path=zarr_path, receipt=lab_receipt, decided_by="pytest"
            )
        assert _row(registry, recording["recording_id"]) is None
    finally:
        registry.close()


def test_an_external_store_whose_claim_lost_the_minting_block_is_not_registered(tmp_path) -> None:
    recording = _imported(tmp_path)
    manifest_path = Path(recording["recording_dir"]) / "recording_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest.pop("session_id_minting")
    manifest_path.write_text(json.dumps(manifest))
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises((RecordingIdentityAuthorityError, ValueError)):
            _sync(registry, recording)
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0
    finally:
        registry.close()


def test_a_sealed_store_whose_root_claims_the_external_class_is_not_registered_as_external(
    tmp_path, monkeypatch
) -> None:
    """A root attribute alone never makes an import external: the claim has no
    minting block and the receipt is the lab importer's, so the import is a
    sealed one. Its root then claims a class its row does not hold, and the
    sync stops before anything of the store is projected."""

    plan, receipt = _publish_current_import(tmp_path, monkeypatch)
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    root.attrs["intake_class"] = INTAKE_CLASS_EXTERNAL
    evidence = collect_regular_source_recording_identity(plan.zarr_path)
    assert import_intake_class(evidence, receipt) is None
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(
            RecordingIdentityAuthorityError,
            match="the store root states intake_class='external_unsealed_v1' but "
                  "recordings.intake_class of recording-a is None",
        ):
            registry.synchronize_recording_import(
                zarr_path=plan.zarr_path, receipt=receipt, decided_by="pytest"
            )
        classes = [
            row[0] for row in registry.conn.execute("SELECT intake_class FROM recordings;")
        ]
        assert INTAKE_CLASS_EXTERNAL not in classes
    finally:
        registry.close()


@pytest.mark.parametrize("stated", [INTAKE_CLASS_SEALED, "garbage"])
def test_a_sealed_store_whose_root_states_any_class_is_not_registered(
    tmp_path, monkeypatch, stated
) -> None:
    """The sealed route writes no class: not to the root, not to the row.

    So a sealed store whose root states one, even the sealed route's own
    name, disagrees with its row and is refused, at its first registration
    and at a later sync. No store in the lab's recording store carried the
    attribute when this was written (696 roots read, 2027-01-01). If the
    sealed importer ever writes the label to the root, the registration must
    write it to the row in the same change, or every sealed import stops here.
    """

    plan, receipt = _publish_current_import(tmp_path, monkeypatch)
    root = zarr.open_group(str(plan.zarr_path), mode="r+", use_consolidated=False)
    root.attrs["intake_class"] = stated
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(RecordingIdentityAuthorityError, match="intake_class"):
            registry.synchronize_recording_import(
                zarr_path=plan.zarr_path, receipt=receipt, decided_by="pytest"
            )
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM recordings WHERE intake_class IS NOT NULL;"
        ).fetchone()[0] == 0

        # Registered without the attribute, then the root gains it: the sync
        # stops and the rows stay as they were.
        del root.attrs["intake_class"]
        registry.synchronize_recording_import(
            zarr_path=plan.zarr_path, receipt=receipt, decided_by="pytest"
        )
        before = _everything_but(registry)
        root.attrs["intake_class"] = stated
        with pytest.raises(RecordingIdentityAuthorityError, match="intake_class"):
            registry.synchronize_recording_import(
                zarr_path=plan.zarr_path, receipt=None, decided_by="pytest"
            )
        assert _everything_but(registry) == before
    finally:
        registry.close()


def test_the_replay_verifier_rebuilds_an_external_clock_from_the_stored_frame_table(
    tmp_path,
) -> None:
    """``load_verified_recording_import_receipt`` refused every external store
    before step 4b (the sealed clock loader refuses a frame table of another
    Orange). It now verifies one with the external loader, and refuses a frame
    table that changed even when its size and modification time did not."""

    recording = _imported(tmp_path)
    zarr_path = Path(recording["zarr_path"])
    assert load_verified_recording_import_receipt(zarr_path) == _receipt(zarr_path)

    table = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}_meta.csv"
    stat_before = table.stat()
    rows = _rows()
    rows[5][3] = -481  # the same size, another PTP offset
    table.chmod(0o644)
    _write_table(table, rows)
    os.utime(table, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
    table.chmod(0o444)
    assert table.stat().st_size == stat_before.st_size
    with pytest.raises(RecordingIdentityAuthorityError, match="clock"):
        load_verified_recording_import_receipt(zarr_path)

    # Such a store gets no registry row.
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(RecordingIdentityAuthorityError, match="clock"):
            _sync(registry, recording)
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0
    finally:
        registry.close()


def _frame_domain_node(recording: dict):
    root = zarr.open_group(recording["zarr_path"], mode="r+", use_consolidated=False)
    record = dict(root.attrs)["external_intake"]
    return root, record, root[record["frame_count_proof"]["node"]]


def test_an_import_declares_what_stands_behind_its_frame_count(tmp_path) -> None:
    from fisheye.shared.acquisition_frame_count_proof import (
        ACQUISITION_FRAME_COUNT_PROOF_ATTR,
        PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
    )

    recording = _imported(tmp_path)
    _root, record, node = _frame_domain_node(recording)
    named = record["frame_count_proof"]
    assert set(named) == {"proof", "record_sha256", "attr", "node"}
    assert named["proof"] == PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS
    assert named["attr"] == ACQUISITION_FRAME_COUNT_PROOF_ATTR
    assert named["node"] == f"analysis/acquisition_camera_frames/{SERIAL}"
    proof = dict(node.attrs)[ACQUISITION_FRAME_COUNT_PROOF_ATTR]
    assert dict(node.attrs)[f"{ACQUISITION_FRAME_COUNT_PROOF_ATTR}_sha256"] == named["record_sha256"]
    assert proof["decoded_count"] is False
    assert (
        proof["source_total_frames"]
        == proof["container_frame_count"]["value"]
        == proof["frame_table"]["row_count"]
        == len(_rows())
    )
    assert proof["container_frame_count"]["method"] == "ffprobe_stream_nb_frames"
    assert proof["frame_table"]["sha256"] == record["files"]["frame_table"]["sha256"]
    assert proof["source_video_sha256"] == record["files"]["video"]["sha256"]
    assert "frame_count_proof_record" not in record["not_done_by_this_import"]
    # The public verifier, the one a training base step calls, accepts it.
    verify_external_recording_import(recording["zarr_path"], hash_files=True)


def test_an_external_store_whose_frame_count_proof_is_gone_or_changed_gets_no_registry_row(
    tmp_path,
) -> None:
    from fisheye.shared.acquisition_frame_count_proof import ACQUISITION_FRAME_COUNT_PROOF_ATTR

    recording = _imported(tmp_path)
    _root, _record_, node = _frame_domain_node(recording)
    kept = dict(node.attrs)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        # Changed: another container count, digest left as it was.
        changed = json.loads(json.dumps(kept[ACQUISITION_FRAME_COUNT_PROOF_ATTR]))
        changed["container_frame_count"]["value"] += 1
        node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR] = changed
        zarr.consolidate_metadata(recording["zarr_path"])
        with pytest.raises(
            RecordingIdentityAuthorityError, match="frame-count proof does not verify"
        ):
            _sync(registry, recording)

        # Gone.
        del node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR]
        zarr.consolidate_metadata(recording["zarr_path"])
        with pytest.raises(
            RecordingIdentityAuthorityError, match="declares no frame-count proof"
        ):
            _sync(registry, recording)
        with pytest.raises(RecordingIdentityAuthorityError, match="frame-count proof"):
            verify_external_recording_import(recording["zarr_path"])
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0

        # Put back exactly: it registers.
        node.attrs[ACQUISITION_FRAME_COUNT_PROOF_ATTR] = kept[ACQUISITION_FRAME_COUNT_PROOF_ATTR]
        zarr.consolidate_metadata(recording["zarr_path"])
        _sync(registry, recording)
        assert _row(registry, recording["recording_id"])["intake_class"] == INTAKE_CLASS_EXTERNAL
    finally:
        registry.close()


def test_a_frame_count_proof_the_record_does_not_name_gets_no_registry_row(tmp_path) -> None:
    """Re-stamped with another, self-consistent record: it verifies on its
    own, but it is not the proof the receipt binds through the record."""

    from fisheye.shared.acquisition_frame_count_proof import ACQUISITION_FRAME_COUNT_PROOF_ATTR
    from fisheye.shared.coordinate_record import stamp_and_bind_persisted_coordinate_record

    recording = _imported(tmp_path)
    _root, _record_, node = _frame_domain_node(recording)
    other = json.loads(json.dumps(dict(node.attrs)[ACQUISITION_FRAME_COUNT_PROOF_ATTR]))
    other["method_details"] = {"note": "stamped again after the import"}
    stamp_and_bind_persisted_coordinate_record(
        node, other, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR
    )
    zarr.consolidate_metadata(recording["zarr_path"])
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(
            RecordingIdentityAuthorityError,
            match="not the one the external_intake record names",
        ):
            _sync(registry, recording)
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0
    finally:
        registry.close()


def test_an_external_store_with_a_writable_file_gets_no_registry_row(tmp_path) -> None:
    recording = _imported(tmp_path)
    video = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4"
    video.chmod(0o644)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(RecordingIdentityAuthorityError, match="not a read-only regular file"):
            _sync(registry, recording)
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0
    finally:
        registry.close()


def test_an_external_store_whose_file_changed_size_gets_no_registry_row(tmp_path) -> None:
    """Size alone: the modification time and the mode are put back."""

    recording = _imported(tmp_path)
    video = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4"
    before = video.lstat()
    video.chmod(0o644)
    with open(video, "ab") as handle:
        handle.write(b"\0")
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    video.chmod(before.st_mode & 0o777)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(RecordingIdentityAuthorityError, match="another size than recorded"):
            _sync(registry, recording)
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0
    finally:
        registry.close()


def test_a_manifest_whose_full_stream_names_another_file_gets_no_registry_row(tmp_path) -> None:
    """The manifest is not bound by the receipt; its stream must still be the
    video the ``external_intake`` record names."""

    recording = _imported(tmp_path)
    manifest_path = Path(recording["recording_dir"]) / "recording_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Another file that exists in the store, so only the comparison can refuse.
    manifest["video_streams"]["streams"]["full"]["video"] = f"cams/Cam{SERIAL}_meta.csv"
    mode = manifest_path.stat().st_mode & 0o777
    manifest_path.chmod(mode | 0o200)
    manifest_path.write_text(json.dumps(manifest))
    manifest_path.chmod(mode)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        with pytest.raises(RecordingIdentityAuthorityError):
            _sync(registry, recording)
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 0
    finally:
        registry.close()


def test_a_protocol_planted_in_a_stimulus_run_reads_as_null_for_an_external_recording(
    tmp_path,
) -> None:
    """The registry reads a protocol from the latest stimulus run's
    ``protocol_json``, not from a root attribute; an external recording has
    none, whatever a stimulus run in its store states."""

    recording = _imported(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, recording)
        root = zarr.open_group(recording["zarr_path"], mode="r+", use_consolidated=False)
        runs = root.require_group("analysis").require_group("stimulus_runs")
        runs.attrs["latest"] = "planted"
        runs.require_group("planted").attrs["protocol_json"] = json.dumps(
            {"protocol_name": "phototaxis_v2"}
        )
        zarr.consolidate_metadata(recording["zarr_path"])
        _sync(registry, recording, first=False)
        _assert_unknown_facts_are_null(registry, recording["recording_id"])
        for table in ("recordings", "provenance"):
            values = [
                row[0] for row in registry.conn.execute(f"SELECT protocol_name FROM {table};")
            ]
            assert values == [None], table
    finally:
        registry.close()


def test_the_public_verifier_accepts_an_import_and_names_what_it_checked(tmp_path) -> None:
    # The function a consumer outside the registry and the intake package
    # calls: the same check the registry runs before it writes a row.
    recording = _imported(tmp_path)
    evidence, receipt, recording_dir, record = verify_external_recording_import(
        recording["zarr_path"]
    )
    assert evidence.identity.recording_id == recording["recording_id"]
    assert receipt.receipt_sha256 == recording["receipt_sha256"]
    assert recording_dir == Path(recording["recording_dir"])
    assert record["intake_class"] == INTAKE_CLASS_EXTERNAL
    assert record["files"]["video"]["sha256"] == recording["video_sha256"]
    assert import_intake_class(evidence, receipt) == INTAKE_CLASS_EXTERNAL


def test_the_public_verifier_refuses_a_store_whose_file_was_changed(tmp_path) -> None:
    recording = _imported(tmp_path)
    table = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}_meta.csv"
    table.chmod(0o644)
    with pytest.raises(RecordingIdentityAuthorityError, match="not a read-only regular file"):
        verify_external_recording_import(recording["zarr_path"])


def test_the_public_verifier_refuses_a_sealed_import(tmp_path, monkeypatch) -> None:
    plan, _receipt_ = _publish_current_import(tmp_path, monkeypatch)
    with pytest.raises(RecordingIdentityAuthorityError, match="session_id_minting"):
        verify_external_recording_import(plan.zarr_path)


# ----------------------------------- F: one frame table, one recording


def _other_serial_with_the_frame_table_of(tmp_path: Path, first: dict) -> dict:
    """Import a second folder: another camera serial, the first one's frame table."""

    folder = tmp_path / "2026_11_11_18_05_58"
    folder.mkdir()
    (folder / f"Cam{OTHER_SERIAL}.mp4").write_bytes(b"placeholder video bytes" + b"other")
    shutil.copyfile(
        Path(first["recording_dir"]) / "cams" / f"Cam{SERIAL}_meta.csv",
        folder / f"Cam{OTHER_SERIAL}_meta.csv",
    )
    (folder / f"Cam{OTHER_SERIAL}_meta.csv").chmod(0o644)
    second = _one(_run(tmp_path, folder, attempt="a2"))
    assert second["recording_id"] != first["recording_id"]
    assert (
        second["session_id_minting"]["frame_table_sha256"]
        == first["session_id_minting"]["frame_table_sha256"]
    )
    return second


def test_the_same_frame_table_under_another_camera_serial_is_refused_with_a_readable_error(
    tmp_path,
) -> None:
    first = _imported(tmp_path)
    second = _other_serial_with_the_frame_table_of(tmp_path, first)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        _sync(registry, first)
        with pytest.raises(RecordingIdentityProjectionConflict) as caught:
            _sync(registry, second)
        message = str(caught.value)
        assert (
            f"is already registered as {first['recording_id']} (camera serial {SERIAL})"
            in message
        )
        assert (
            f"it cannot also be registered as {second['recording_id']} "
            f"(camera serial {OTHER_SERIAL})" in message
        )
        assert "one frame table belongs to one recording" in message
        assert _row(registry, second["recording_id"]) is None
        assert registry.conn.execute(
            "SELECT COUNT(*) FROM recording_identity_revisions;"
        ).fetchone()[0] == 1
        # The first recording is registered as before, and registers again.
        _sync(registry, first, first=False)
        assert _row(registry, first["recording_id"])["intake_class"] == INTAKE_CLASS_EXTERNAL
    finally:
        registry.close()


# --------------------------------------------------- prune and re-import


def test_a_claim_states_the_frame_table_checksum_in_lower_case_only(tmp_path) -> None:
    """The duplicate-frame-table trigger compares the stored text exactly, so
    the same checksum in another letter case would pass it. No such claim can
    reach the registry: the claim itself accepts 64 lower-case hex only."""

    from fisheye.shared.source_recording_identity import (
        SessionIdMinting,
        SourceRecordingIdentityError,
    )

    recording = _imported(tmp_path)
    manifest = json.loads(
        (Path(recording["recording_dir"]) / "recording_manifest.json").read_text()
    )
    minting = manifest["session_id_minting"]
    assert SessionIdMinting.from_mapping(minting).frame_table_sha256 == minting["frame_table_sha256"]
    shouted = {**minting, "frame_table_sha256": minting["frame_table_sha256"].upper()}
    assert shouted != minting
    with pytest.raises(SourceRecordingIdentityError, match="64 lowercase hexadecimal"):
        SessionIdMinting.from_mapping(shouted)


def test_a_pruned_and_re_imported_external_recording_has_the_same_class(tmp_path) -> None:
    """``prune_stale_datasets`` never selects a dataset that is bound to a
    verified import, so the ``recordings`` row of an external recording stays,
    with its class, even when every temporary-root dataset is pruned. A delete
    of the row is refused by the foreign key. Importing the same folder again
    and registering it again leaves one row with the same class."""

    folder = _folder(tmp_path)
    kept = tmp_path / "kept_copy"
    shutil.copytree(folder, kept)
    recording = _one(_run(tmp_path, folder))
    recording_id = recording["recording_id"]
    registry_path = _registry_file(tmp_path)
    registry = Registry(registry_path)
    try:
        _sync(registry, recording)
        # A scratch dataset under the same temporary root, which prune selects.
        scratch = tmp_path / "scratch" / "scratch_analysis.zarr"
        zarr.open_group(str(scratch), mode="w", zarr_format=3).attrs.update(
            {"session_uuid": "scratch-session", "recording_id": "scratch-recording",
             "recording_name": "scratch", "recording_type": "behavior"}
        )
        assert registry.scan_zarr(scratch) is not None
        before = _row(registry, recording_id)
    finally:
        registry.close()

    assert prune_stale_datasets.main(
        ["--registry", str(registry_path), "--execute", "--backup",
         str(tmp_path / "before_prune.sqlite"), "--include-temp-root", "all-temp",
         "--json", str(tmp_path / "prune.json")]
    ) == 0
    report = json.loads((tmp_path / "prune.json").read_text())
    assert report["execute_result"]["deleted_dataset_count"] == 1
    assert [item["recording_id"] for item in report["authority_bound_review"]["datasets"]] == [
        recording_id
    ]

    registry = Registry(registry_path)
    try:
        assert _row(registry, "scratch-recording") is None
        assert _row(registry, recording_id) == before
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            registry.conn.execute("DELETE FROM recordings WHERE recording_id = ?;", (recording_id,))
        registry.conn.rollback()

        # The same folder again: already imported, the same recording id.
        shutil.rmtree(folder)
        shutil.copytree(kept, folder)
        again = _one(_run(tmp_path, folder, attempt="a2"))
        assert again["recording_id"] == recording_id and again["state"] == "already_imported"
        _sync(registry, again)
        after = _row(registry, recording_id)
        assert after["intake_class"] == INTAKE_CLASS_EXTERNAL
        assert registry.conn.execute("SELECT COUNT(*) FROM recordings;").fetchone()[0] == 1
        assert {k: v for k, v in after.items() if k != "updated_utc"} == {
            k: v for k, v in before.items() if k != "updated_utc"
        }
    finally:
        registry.close()


# ------------------------------------- E: registration through the gateway


def test_import_external_then_register_external_end_to_end(tmp_path) -> None:
    """``import-external`` into a store under tmp, ``register-external`` into
    a registry under tmp through the single-writer gateway, then the two
    views: the class and its label are ``external_unsealed_v1`` and every fact
    the producer did not record is NULL."""

    result = _run(tmp_path, _folder(tmp_path)).to_json()
    (recording,) = result["recordings"]
    # The import registers nothing and says so.
    assert result["registered"] is False
    registry_path = _registry_file(tmp_path)
    assert registered_intake_class(registry_path, recording["recording_id"]) is None

    document = register_external(
        [recording["zarr_path"]], writer=_writer(tmp_path, registry_path)
    )
    assert document["schema"] == registration.EXTERNAL_REGISTRATION_SCHEMA
    assert document["status"] == "registered" and document["registered"] is True
    assert document["intake_class"] == INTAKE_CLASS_EXTERNAL
    (bound,) = document["recordings"]
    assert bound["recording_id"] == recording["recording_id"]
    assert bound["receipt_sha256"] == recording["receipt_sha256"]
    assert bound["intake_class"] == INTAKE_CLASS_EXTERNAL
    assert len(_backups(registry_path)) == 1

    registry = Registry(registry_path)
    try:
        assert _row(registry, recording["recording_id"])["intake_class"] == INTAKE_CLASS_EXTERNAL
        _assert_unknown_facts_are_null(registry, recording["recording_id"])
        overview = _view(registry, "recording_overview", recording["recording_id"])
        assert overview["camera_id"] == SERIAL
        assert overview["recording_path"] == recording["recording_dir"]
        discovery = _view(registry, "recording_discovery", recording["recording_id"])
        assert discovery["analysis_zarr_path"] == recording["zarr_path"]
    finally:
        registry.close()

    # Registering again publishes nothing: the registry file and the backup
    # folder are as they were.
    bytes_before = registry_path.read_bytes()
    again = register_external([recording["zarr_path"]], writer=_writer(tmp_path, registry_path))
    assert again["status"] == "already_registered" and again["registered"] is True
    assert again["recordings"] == document["recordings"]
    assert registry_path.read_bytes() == bytes_before
    assert len(_backups(registry_path)) == 1


def test_the_register_external_command_prints_one_document_and_exits_0(tmp_path, capfd) -> None:
    recording = _imported(tmp_path)
    registry_path = _registry_file(tmp_path)
    code = intake_cli.main(
        [
            "register-external", recording["zarr_path"],
            "--registry", str(registry_path), "--writer-host", HOST,
            "--writer-lock-path", str(tmp_path / "writer.lock"),
            "--shadow-temp-root", str(tmp_path / "shadows"),
            "--shadow-backup-dir", str(tmp_path / "backups"),
        ]
    )
    document = json.loads(capfd.readouterr().out)
    assert code == EXIT_DONE
    assert document["status"] == "registered" and document["registered"] is True
    assert registered_intake_class(registry_path, recording["recording_id"]) == (
        INTAKE_CLASS_EXTERNAL
    )

    # A second recording with the first one's frame table is refused with 65
    # and the readable error; the registry file is as it was.
    second = _other_serial_with_the_frame_table_of(tmp_path, recording)
    bytes_before = registry_path.read_bytes()
    code = intake_cli.main(
        [
            "register-external", second["zarr_path"],
            "--registry", str(registry_path), "--writer-host", HOST,
            "--writer-lock-path", str(tmp_path / "writer.lock"),
            "--shadow-temp-root", str(tmp_path / "shadows"),
            "--shadow-backup-dir", str(tmp_path / "backups"),
        ]
    )
    refusal = json.loads(capfd.readouterr().out)
    assert code == EXIT_REFUSED
    assert refusal["error"] == "external_registration_refused"
    assert f"is already registered as {recording['recording_id']}" in refusal["message"]
    assert registry_path.read_bytes() == bytes_before


def test_the_cameras_of_one_folder_are_registered_in_one_publication(tmp_path) -> None:
    result = _run(tmp_path, _folder(tmp_path, serials=(SERIAL, OTHER_SERIAL))).to_json()
    recordings = result["recordings"]
    assert len(recordings) == 2
    registry_path = _registry_file(tmp_path)
    document = register_external(
        [item["zarr_path"] for item in recordings], writer=_writer(tmp_path, registry_path)
    )
    assert document["status"] == "registered"
    assert len(_backups(registry_path)) == 1
    registry = Registry(registry_path)
    try:
        stored = registry.conn.execute(
            "SELECT camera_id, intake_class FROM recordings ORDER BY camera_id;"
        ).fetchall()
        assert [tuple(row) for row in stored] == [
            (SERIAL, INTAKE_CLASS_EXTERNAL), (OTHER_SERIAL, INTAKE_CLASS_EXTERNAL),
        ]
    finally:
        registry.close()


def test_register_external_refuses_off_the_writer_host(tmp_path) -> None:
    recording = _imported(tmp_path)
    registry_path = _registry_file(tmp_path)
    bytes_before = registry_path.read_bytes()
    with pytest.raises(IntakeRefused, match="is not the registry writer"):
        register_external(
            [recording["zarr_path"]],
            writer=_writer(tmp_path, registry_path, host="another-host.example.org"),
        )
    assert registry_path.read_bytes() == bytes_before


def test_register_external_refuses_a_sealed_import(tmp_path, monkeypatch) -> None:
    plan, _receipt_ = _publish_current_import(tmp_path, monkeypatch)
    registry_path = _registry_file(tmp_path)
    bytes_before = registry_path.read_bytes()
    with pytest.raises(IntakeRefused) as caught:
        register_external([plan.zarr_path], writer=_writer(tmp_path, registry_path))
    assert caught.value.code == "not_an_external_import"
    assert registry_path.read_bytes() == bytes_before


def test_register_external_refuses_a_store_that_does_not_verify(tmp_path) -> None:
    recording = _imported(tmp_path)
    (Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4").chmod(0o644)
    registry_path = _registry_file(tmp_path)
    bytes_before = registry_path.read_bytes()
    with pytest.raises(IntakeRefused, match="not a read-only regular file") as caught:
        register_external([recording["zarr_path"]], writer=_writer(tmp_path, registry_path))
    assert caught.value.code == "external_recording_fails_verification"
    assert registry_path.read_bytes() == bytes_before
    assert _backups(registry_path) == []


def test_register_external_refuses_the_canonical_registry_for_a_recording_outside_the_lab_store(
    tmp_path, canonical_registry_under_tmp
) -> None:
    """An external recording imported into another store root (here the test's
    scratch store) is not the lab store's, and the canonical registry does not
    take it."""

    recording = _imported(tmp_path)
    canonical_registry_under_tmp.parent.mkdir()
    Registry(canonical_registry_under_tmp).close()
    bytes_before = canonical_registry_under_tmp.read_bytes()
    with pytest.raises(IntakeRefused) as caught:
        register_external(
            [recording["zarr_path"]], writer=_writer(tmp_path, canonical_registry_under_tmp)
        )
    assert caught.value.code == "external_recording_outside_the_lab_store"
    assert canonical_registry_under_tmp.read_bytes() == bytes_before


def test_an_import_into_the_lab_store_is_registered_in_the_canonical_registry(
    tmp_path, monkeypatch, canonical_registry_under_tmp
) -> None:
    """The first real import, on fixtures: the lab's store and the canonical
    registry are both folders under tmp_path (the constants are pointed there;
    no test names the real ones)."""

    from fisheye.intake import delivery

    lab = tmp_path / "recordings"  # the store root the _run helper imports into
    lab.mkdir()
    monkeypatch.setattr(delivery, "DEFAULT_DESTINATION_ROOT", lab)
    monkeypatch.setattr(registration, "DEFAULT_DESTINATION_ROOT", lab)
    folder = _folder(tmp_path)
    result = _run(tmp_path, folder).to_json()
    (recording,) = result["recordings"]
    assert result["store_root"] == str(lab) and list(folder.iterdir()) == []

    canonical_registry_under_tmp.parent.mkdir()
    Registry(canonical_registry_under_tmp).close()
    document = register_external(
        [recording["zarr_path"]], writer=_writer(tmp_path, canonical_registry_under_tmp)
    )
    assert document["status"] == "registered"
    registry = Registry(canonical_registry_under_tmp)
    try:
        assert _row(registry, recording["recording_id"])["intake_class"] == INTAKE_CLASS_EXTERNAL
        _assert_unknown_facts_are_null(registry, recording["recording_id"])
    finally:
        registry.close()


def test_a_path_through_a_symbolic_link_inside_the_lab_store_is_outside_it(
    tmp_path, monkeypatch, canonical_registry_under_tmp
) -> None:
    """Found in review: the check compared path text, while the registry
    stores the resolved path, so a link inside the lab's store registered a
    recording kept elsewhere into the canonical registry."""

    recording = _imported(tmp_path)
    lab = tmp_path / "labstore" / "recordings"
    lab.mkdir(parents=True)
    monkeypatch.setattr(registration, "DEFAULT_DESTINATION_ROOT", lab)
    name = Path(recording["recording_dir"]).name
    os.symlink(recording["recording_dir"], lab / name)
    through_the_link = lab / name / "zarr" / Path(recording["zarr_path"]).name
    assert through_the_link.exists()

    canonical_registry_under_tmp.parent.mkdir()
    Registry(canonical_registry_under_tmp).close()
    bytes_before = canonical_registry_under_tmp.read_bytes()
    with pytest.raises(IntakeRefused) as caught:
        register_external(
            [through_the_link], writer=_writer(tmp_path, canonical_registry_under_tmp)
        )
    assert caught.value.code == "external_recording_outside_the_lab_store"
    assert canonical_registry_under_tmp.read_bytes() == bytes_before


def _change_keeping_size_time_and_mode(path: Path) -> None:
    before = path.lstat()
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.chmod(0o644)
    path.write_bytes(bytes(data))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    path.chmod(before.st_mode & 0o777)


def test_register_external_reads_every_file_in_full_before_a_first_registration(
    tmp_path,
) -> None:
    """Found in review: an import whose last check failed leaves its receipt
    in the store, and size and modification time alone registered it."""

    recording = _imported(tmp_path)
    video = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}.mp4"
    _change_keeping_size_time_and_mode(video)
    # Without a full read the changed store still verifies.
    verify_external_recording_import(Path(recording["zarr_path"]))
    registry_path = _registry_file(tmp_path)
    bytes_before = registry_path.read_bytes()
    with pytest.raises(IntakeRefused, match="every file read in full") as caught:
        register_external([recording["zarr_path"]], writer=_writer(tmp_path, registry_path))
    assert caught.value.code == "external_recording_fails_verification"
    assert registry_path.read_bytes() == bytes_before
    assert _backups(registry_path) == []


def test_register_external_refuses_a_store_file_with_a_name_outside_the_store(
    tmp_path,
) -> None:
    recording = _imported(tmp_path)
    table = Path(recording["recording_dir"]) / "cams" / f"Cam{SERIAL}_meta.csv"
    other_name = tmp_path / "a_name_outside_the_store.csv"
    os.link(table, other_name)
    registry_path = _registry_file(tmp_path)
    bytes_before = registry_path.read_bytes()
    with pytest.raises(IntakeRefused) as caught:
        register_external([recording["zarr_path"]], writer=_writer(tmp_path, registry_path))
    assert caught.value.code == "external_store_file_has_another_name"
    assert caught.value.details == {"files": [f"cams/Cam{SERIAL}_meta.csv"]}
    assert registry_path.read_bytes() == bytes_before

    other_name.unlink()
    document = register_external(
        [recording["zarr_path"]], writer=_writer(tmp_path, registry_path)
    )
    assert document["status"] == "registered"


def test_a_registered_recording_is_not_read_in_full_again(tmp_path, monkeypatch) -> None:
    """The full read is made once, before the row exists. A second
    ``register-external`` answers from the registry; a later change of a
    file with its size, time and mode put back is not found by it."""

    recording = _imported(tmp_path)
    registry_path = _registry_file(tmp_path)
    register_external([recording["zarr_path"]], writer=_writer(tmp_path, registry_path))
    calls = []
    verify = registration._require_finished_external_import
    monkeypatch.setattr(
        registration, "_require_finished_external_import",
        lambda *args, **kwargs: calls.append(args) or verify(*args, **kwargs),
    )
    again = register_external([recording["zarr_path"]], writer=_writer(tmp_path, registry_path))
    assert again["status"] == "already_registered" and calls == []
