"""Registry projection of each recording's effective fish (migration 082)."""

from __future__ import annotations

import sqlite3

import pytest
import zarr

from fisheye.registry.db import Registry
from fisheye.registry.migrations import ADDITIVE_MIGRATIONS, LATEST_MIGRATION_VERSION
from fisheye.registry.recording_fish_resolutions import extract_recording_fish_resolution_rows
from fisheye.shared import zebrobot_usage_link_correction as ulc
from fisheye.utils import subject_fish_resolution as sfr

REF = "obsctx_" + "3f" * 32
Z5 = "5a50397a-55fc-4c5b-931f-221d679e96ad"
Z6 = "a21ac2c1-6f7c-45e6-9ce8-bfaadf7398db"
Z7 = "77777777-7777-4777-8777-777777777777"
SERVICE = {"zebrobot_base_url": "http://mzb.test", "service_commit": "f" * 40}
CORRECTION = {
    "id": 1, "recording_ref": REF, "member_fish_id": None, "recorded_fish_id": Z5,
    "recorded_fish_revision": 2, "fish_id": Z6, "fish_revision": 2, "dish_id": "19498_4",
    "unit_id": "19498_4:C2", "supersedes": None, "attested_by": "delahantyj",
    "evidence": "arena_3 held Z6", "corrected_at": "2026-11-30T22:20:01.123456Z",
}


def _archive(tmp_path, correction=CORRECTION):
    path = tmp_path / "rec.zarr"
    zarr.open_group(str(path), mode="w").require_group("analysis")
    body = {"recording_ref": REF, "ref_kind": "observation_context", "dish_id": "19498_4",
            "fish_id": Z5, "fish_revision": 2}
    sealed = ulc.SealedUsageLink.from_snapshot({"schema_version": 4, "usage_link_request": {"body": body}})
    source = sfr.SealedLinkSource(sealed, "unified_run", "ab" * 32, "http://mzb.test")
    served = {**body, "correction": correction, "members": []}
    resolved = ulc.apply_usage_link_corrections(sealed, served)
    sfr.publish_resolution(path, source, resolved, service=SERVICE,
                           resolved_at_utc="2026-12-01T12:00:00.000000Z")
    return zarr.open_group(str(path), mode="r", use_consolidated=True)


def _registry(tmp_path):
    registry = Registry(tmp_path / "registry.sqlite")
    for recording_id, fish in (("rec_a3", Z5), ("rec_a4", Z7)):
        registry.upsert_recording(recording_id=recording_id)
        registry.upsert_dataset(
            f"ds_{recording_id}", session_uuid=f"session-{recording_id}",
            zarr_path=tmp_path / f"{recording_id}.zarr", recording_id=recording_id,
            artifact_kind="source_recording", zarr_use="training",
        )
        registry.upsert_subject_snapshot_entities(
            f"ds_{recording_id}", recording_id=recording_id,
            snapshot={"subject_ids": [fish], "subject_count": 1}, snapshot_source="test",
        )
    return registry


def test_migration_082_is_the_additive_latest():
    assert LATEST_MIGRATION_VERSION >= 82 and 82 in ADDITIVE_MIGRATIONS


def test_an_archive_without_a_resolution_projects_no_rows(tmp_path):
    root = zarr.open_group(str(tmp_path / "rec.zarr"), mode="w")
    assert extract_recording_fish_resolution_rows(root, recording_id="r", updated_utc="t") == []


def test_the_effective_view_overlays_the_correction_and_keeps_the_sealed_fish(tmp_path):
    registry = _registry(tmp_path)
    rows = extract_recording_fish_resolution_rows(
        _archive(tmp_path), recording_id="rec_a3", updated_utc="2026-12-01T12:00:01Z"
    )
    registry.replace_recording_fish_resolutions("ds_rec_a3", rows)
    registry.close()
    with sqlite3.connect(tmp_path / "registry.sqlite") as conn:
        view = conn.execute(
            "SELECT recording_id, sealed_subject_id, effective_subject_id, source, correction_id, unit_id "
            "FROM recording_subjects_effective ORDER BY recording_id"
        ).fetchall()
        as_recorded = conn.execute(
            "SELECT recording_id, subject_id FROM recording_subjects ORDER BY recording_id"
        ).fetchall()
        stored = conn.execute(
            "SELECT resolution_status, recording_ref, resolved_at_utc, correction_attested_by "
            "FROM recording_fish_resolutions"
        ).fetchone()
    assert view == [
        ("rec_a3", Z5, Z6, "metazebrobot_correction", 1, "19498_4:C2"),
        ("rec_a4", Z7, Z7, "unresolved", None, None),
    ]
    assert as_recorded == [("rec_a3", Z5), ("rec_a4", Z7)]  # unchanged
    assert stored == ("served", REF, "2026-12-01T12:00:00.000000Z", "delahantyj")


def test_fish_unknown_reads_null_in_the_view(tmp_path):
    registry = _registry(tmp_path)
    unknown = {**CORRECTION, "fish_id": None, "fish_revision": None, "unit_id": None}
    rows = extract_recording_fish_resolution_rows(
        _archive(tmp_path, unknown), recording_id="rec_a3", updated_utc="t"
    )
    registry.replace_recording_fish_resolutions("ds_rec_a3", rows)
    (effective,) = registry.conn.execute(
        "SELECT effective_subject_id FROM recording_subjects_effective WHERE recording_id = 'rec_a3'"
    ).fetchone()
    assert effective is None


def test_replacing_rows_is_whole_per_dataset(tmp_path):
    registry = _registry(tmp_path)
    rows = extract_recording_fish_resolution_rows(_archive(tmp_path), recording_id="rec_a3", updated_utc="t")
    registry.replace_recording_fish_resolutions("ds_rec_a3", rows)
    registry.replace_recording_fish_resolutions("ds_rec_a3", rows)
    assert registry.conn.execute("SELECT COUNT(*) FROM recording_fish_resolutions").fetchone()[0] == 1
    registry.replace_recording_fish_resolutions("ds_rec_a3", [])
    assert registry.conn.execute("SELECT COUNT(*) FROM recording_fish_resolutions").fetchone()[0] == 0


def test_a_sealed_row_must_name_its_sealed_fish(tmp_path):
    registry = _registry(tmp_path)
    rows = extract_recording_fish_resolution_rows(
        _archive(tmp_path, correction=None), recording_id="rec_a3", updated_utc="t"
    )
    rows[0]["effective_fish_id"] = Z6
    with pytest.raises(sqlite3.IntegrityError):
        registry.replace_recording_fish_resolutions("ds_rec_a3", rows)
