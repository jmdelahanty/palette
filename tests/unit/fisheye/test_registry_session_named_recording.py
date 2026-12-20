"""A store that names only its session attaches to that session's one registered recording."""

from __future__ import annotations

from pathlib import Path

import zarr

from fisheye.registry.db import Registry
from fisheye.registry.session_named_recording import (
    named_by_session_only,
    resolve_session_named_recording,
)

SESSION = "2026-07-21T19-38-32Z_arena_2"
RECORDING = f"{SESSION}_Batman"


def _write_store(
    path: Path,
    *,
    purpose: str,
    recording_id: str,
    session_uuid: str = SESSION,
    recording_name: str = RECORDING,
    recording_path: str | None = None,
    protocol_name: str | None = "Batman",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(path), mode="w")
    attrs: dict[str, object] = {
        "zarr_purpose": purpose,
        "session_uuid": session_uuid,
        "recording_id": recording_id,
        "recording_name": recording_name,
        "recording_type": "behavior",
        "recording_subtype": "free",
        "behavior_mode": "free",
        "artifact_schema_id": "orange_external_ipc_single_clip_v1",
        "rig_id": "omnifin0",
    }
    if recording_path is not None:
        attrs["recording_path"] = recording_path
    if protocol_name is not None:
        attrs["protocol_name"] = protocol_name
    root.attrs.update(attrs)


def _recording_zarr(tmp_path: Path, recording_id: str = RECORDING) -> Path:
    """The recording's own analysis store, registered under its full id."""

    recording_dir = tmp_path / "recordings" / recording_id
    path = recording_dir / "zarr" / f"{recording_id}_analysis.zarr"
    _write_store(path, purpose="analysis", recording_id=recording_id,
                 recording_name=recording_id, recording_path=str(recording_dir))
    return path


def _canary_store(tmp_path: Path, name: str = "web_review_v5") -> Path:
    """A training store elsewhere that names its recording by the bare session."""

    path = tmp_path / "recordings" / ".palette_benchmarks" / "training" / f"{RECORDING}_{name}.zarr"
    _write_store(path, purpose="training", recording_id=SESSION)
    return path


def _recordings(registry: Registry) -> list[tuple]:
    return [tuple(row) for row in registry.conn.execute(
        "SELECT recording_id, session_uuid, recording_name, recording_path, rig_id "
        "FROM recordings ORDER BY recording_id;"
    )]


def _dataset(registry: Registry, zarr_path: Path) -> tuple:
    row = registry.conn.execute(
        "SELECT recording_id, zarr_use, status FROM datasets WHERE zarr_path = ?;",
        (str(zarr_path),),
    ).fetchone()
    return tuple(row)


def test_a_store_naming_only_its_session_joins_the_registered_recording(tmp_path: Path) -> None:
    recording_zarr = _recording_zarr(tmp_path)
    store = _canary_store(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.scan_zarr(recording_zarr)
        before = _recordings(registry)
        assert [row[0] for row in before] == [RECORDING]

        registry.scan_zarr(store)

        # One recording, as before, and none of its own fields were rewritten
        # (its path is still the recording folder, not the benchmark folder).
        assert _recordings(registry) == before
        assert _dataset(registry, store) == (RECORDING, "training", "active")
        # Scanning again changes nothing.
        registry.scan_zarr(store)
        assert _recordings(registry) == before
        assert _dataset(registry, store) == (RECORDING, "training", "active")
    finally:
        registry.close()


def test_several_stores_of_one_recording_all_join_it(tmp_path: Path) -> None:
    recording_zarr = _recording_zarr(tmp_path)
    stores = [_canary_store(tmp_path, name) for name in ("detection_640_v1", "keypoint_review_384_v1")]
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.scan_zarr(recording_zarr)
        for store in stores:
            registry.scan_zarr(store)
        assert [row[0] for row in _recordings(registry)] == [RECORDING]
        assert {_dataset(registry, store)[0] for store in stores} == {RECORDING}
    finally:
        registry.close()


def test_a_session_with_several_recordings_is_not_guessed(tmp_path: Path) -> None:
    # Two cameras of one session: the session name does not say which is meant.
    first = _recording_zarr(tmp_path, f"{SESSION}_Cam1")
    second = _recording_zarr(tmp_path, f"{SESSION}_Cam2")
    store = _canary_store(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.scan_zarr(first)
        registry.scan_zarr(second)
        registry.scan_zarr(store)
        assert _dataset(registry, store)[0] == SESSION  # as the store wrote it
        assert resolve_session_named_recording(registry.conn, SESSION, SESSION) == SESSION
    finally:
        registry.close()


def test_a_recording_registered_under_its_session_name_is_left_alone(tmp_path: Path) -> None:
    # The January 2026 recordings are registered as <session>, with no suffix.
    recording_dir = tmp_path / "recordings" / f"{SESSION}_DefaultScreen"
    recording_zarr = recording_dir / "zarr" / "analysis.zarr"
    _write_store(recording_zarr, purpose="analysis", recording_id=SESSION,
                 recording_name=SESSION, recording_path=str(recording_dir))
    store = _canary_store(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.scan_zarr(recording_zarr)
        registry.scan_zarr(store)
        assert [row[0] for row in _recordings(registry)] == [SESSION]
        assert _dataset(registry, store)[0] == SESSION
    finally:
        registry.close()


def test_without_a_registered_recording_the_store_is_registered_as_written(tmp_path: Path) -> None:
    store = _canary_store(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.scan_zarr(store)
        assert _dataset(registry, store)[0] == SESSION
    finally:
        registry.close()


def test_only_a_bare_session_name_is_resolved(tmp_path: Path) -> None:
    recording_zarr = _recording_zarr(tmp_path)
    registry = Registry(tmp_path / "registry.sqlite")
    try:
        registry.scan_zarr(recording_zarr)
        def resolve(recording_id, session_uuid):
            return resolve_session_named_recording(registry.conn, recording_id, session_uuid)

        assert resolve(SESSION, SESSION) == RECORDING
        # A store that names some other recording is never redirected.
        assert resolve(f"{SESSION}_Other", SESSION) == f"{SESSION}_Other"
        assert resolve(RECORDING, SESSION) == RECORDING
        assert resolve(None, SESSION) is None
        assert resolve(SESSION, None) == SESSION
    finally:
        registry.close()


def test_a_session_named_store_never_writes_the_recordings_own_fields() -> None:
    assert named_by_session_only(SESSION, RECORDING) is True
    assert named_by_session_only(RECORDING, RECORDING) is False
    assert named_by_session_only(None, RECORDING) is False
    assert named_by_session_only(SESSION, None) is False
    # The authority's own registration of a current source recording is never this case.
    assert named_by_session_only(SESSION, RECORDING, authoritative_current_source=True) is False
