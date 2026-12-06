"""Archive record of a parent's effective fish after MetaZebrobot corrections."""

from __future__ import annotations

import copy
import json

import pytest
import zarr

from fisheye.shared import zebrobot_usage_link_correction as ulc
from fisheye.shared.zebrobot_subject_reference import ZebrobotUnavailable
from fisheye.utils import subject_fish_resolution as sfr

BASE = "http://mzb.test"
REF = "obsctx_" + "3f" * 32
Z5 = "5a50397a-55fc-4c5b-931f-221d679e96ad"
Z6 = "a21ac2c1-6f7c-45e6-9ce8-bfaadf7398db"
VERSION = {
    "service_commit": "f5cdb967c6b462fbff28065f38039d3530692136",
    "service_commit_dirty": False,
    "consumer_schema_sha256": "c8e6970354513131a9c084a78205d52991f5e37b8121da65720986ca62be28e0",
    "api_schema_version": 2,
}


def _snapshot():
    body = {
        "recording_ref": REF, "ref_kind": "observation_context", "recording_id": "2026_11_06_15_48_57",
        "dish_id": "19498_4", "fish_id": Z5, "fish_revision": 2, "unit_id": None, "subject_count": 1,
        "rig_id": "omnifin0", "arena_id": "arena_3", "started_at": "2026-11-06T20:48:57Z",
    }
    return {"schema_version": 4, "usage_link_request": {"method": "POST", "path": "/usage-links", "body": body}}


def _source(base_url=BASE):
    return sfr.SealedLinkSource(
        sealed=ulc.SealedUsageLink.from_snapshot(_snapshot()), native_run="unified_run",
        unified_reference_sha256="ab" * 32, base_url=base_url,
    )


def _correction(**changes):
    record = {
        "id": 1, "recording_ref": REF, "member_fish_id": None, "recorded_fish_id": Z5,
        "recorded_fish_revision": 2, "fish_id": Z6, "fish_revision": 2, "dish_id": "19498_4",
        "unit_id": "19498_4:C2", "supersedes": None, "attested_by": "delahantyj",
        "evidence": "arena_3 held Z6", "corrected_at": "2026-11-30T22:20:01.123456Z",
    }
    record.update(changes)
    return record


def _link(correction=None):
    return {
        "recording_ref": REF, "ref_kind": "observation_context", "dish_id": "19498_4",
        "fish_id": Z5, "fish_revision": 2, "correction": correction, "members": [],
    }


def _fetcher(link_status=200, link_body=None, version_status=200):
    seen = []

    def fetch(url):
        seen.append(url)
        if url.endswith("/version"):
            return version_status, copy.deepcopy(VERSION)
        return link_status, copy.deepcopy(link_body if link_body is not None else _link())

    fetch.seen = seen
    return fetch


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = tmp_path / "rec" / "zarr" / "rec_analysis.zarr"
    root = zarr.open_group(str(path), mode="w")
    root.require_group("analysis")
    zarr.consolidate_metadata(str(path))
    monkeypatch.setattr(sfr, "sealed_link_source", lambda zarr_path: _source())
    return path


def _current(path):
    return sfr.current_resolution(zarr.open_group(str(path), mode="r", use_consolidated=True))


def test_a_parent_without_a_link_has_nothing_to_resolve(archive, monkeypatch):
    monkeypatch.setattr(sfr, "sealed_link_source", lambda zarr_path: None)
    fetch = _fetcher()
    found = sfr.resolve_parent_fish(archive, fetch=fetch)
    assert found.outcome == sfr.OUTCOME_NO_LINK and fetch.seen == []
    assert _current(archive) is None


def test_a_correction_is_recorded_beside_the_sealed_fish(archive):
    fetch = _fetcher(link_body=_link(_correction()))
    found = sfr.resolve_parent_fish(archive, fetch=fetch)
    assert fetch.seen == [f"{BASE}/version", f"{BASE}/usage-links/{REF}"]
    assert (found.outcome, found.effective_fish) == (sfr.OUTCOME_RESOLVED, (Z6,))
    current = _current(archive)
    assert current.sha256 == found.resolution_sha256 == sfr.record_sha256(current.record)
    (place,) = current.record["places"]
    assert (place["sealed_fish_id"], place["fish_id"], place["source"]) == (Z5, Z6, ulc.SOURCE_CORRECTION)
    assert place["correction"]["id"] == 1
    assert current.record["usage_link"]["recording_ref"] == REF
    assert current.record["supersedes_resolution"] is None
    run = zarr.open_group(str(archive), mode="r", use_consolidated=False)[f"{sfr.RUNS_PATH}/{current.run_name}"]
    assert run.attrs[sfr.SERVICE_ATTR]["service_commit"] == VERSION["service_commit"]
    assert run.attrs[sfr.SERVICE_ATTR]["consumer_schema_matches_pin"] is True


def test_no_correction_keeps_the_sealed_fish(archive):
    found = sfr.resolve_parent_fish(archive, fetch=_fetcher())
    assert found.effective_fish == (Z5,)
    assert _current(archive).record["places"][0]["source"] == ulc.SOURCE_SEALED


def test_fish_unknown_names_no_effective_fish(archive):
    unknown = _correction(fish_id=None, fish_revision=None, unit_id=None)
    found = sfr.resolve_parent_fish(archive, fetch=_fetcher(link_body=_link(unknown)))
    assert found.effective_fish == ()


def test_an_unchanged_answer_writes_nothing_and_a_new_one_supersedes(archive):
    first = sfr.resolve_parent_fish(archive, fetch=_fetcher())
    again = sfr.resolve_parent_fish(archive, fetch=_fetcher())
    assert again.resolution_sha256 == first.resolution_sha256
    runs = zarr.open_group(str(archive), mode="r", use_consolidated=False)[sfr.RUNS_PATH]
    assert len(list(runs.group_keys())) == 1

    corrected = sfr.resolve_parent_fish(archive, fetch=_fetcher(link_body=_link(_correction())))
    assert corrected.resolution_sha256 != first.resolution_sha256
    current = _current(archive)
    assert current.record["supersedes_resolution"] == first.resolution_sha256
    assert current.effective_fish_ids() == (Z6,)
    runs = zarr.open_group(str(archive), mode="r", use_consolidated=False)[sfr.RUNS_PATH]
    assert len(list(runs.group_keys())) == 2


def test_link_not_found_is_recorded_as_sealed(archive):
    fetch = _fetcher(link_status=404, link_body={"detail": {"error": "usage_link_not_found"}})
    found = sfr.resolve_parent_fish(archive, fetch=fetch)
    assert (found.outcome, found.reason, found.effective_fish) == (sfr.OUTCOME_RESOLVED, ulc.LINK_NOT_FOUND, (Z5,))


@pytest.mark.parametrize("where", ["version", "link"])
def test_unreachable_metazebrobot_is_unresolved_and_writes_nothing(archive, where):
    def fetch(url):
        if where == "version" or not url.endswith("/version"):
            raise ZebrobotUnavailable("zebrobot unreachable")
        return 200, copy.deepcopy(VERSION)

    found = sfr.resolve_parent_fish(archive, fetch=fetch)
    assert found.outcome == sfr.OUTCOME_UNRESOLVED and found.effective_fish is None
    assert _current(archive) is None


def test_no_recorded_base_url_is_unresolved(archive, monkeypatch):
    monkeypatch.setattr(sfr, "sealed_link_source", lambda zarr_path: _source(base_url=None))
    fetch = _fetcher()
    assert sfr.resolve_parent_fish(archive, fetch=fetch).outcome == sfr.OUTCOME_UNRESOLVED
    assert fetch.seen == []


def test_a_contradicting_correction_is_refused_and_writes_nothing(archive):
    bad = _correction(recorded_fish_id=Z6)
    with pytest.raises(ulc.UsageLinkCorrectionRefused):
        sfr.resolve_parent_fish(archive, fetch=_fetcher(link_body=_link(bad)))
    assert _current(archive) is None


def test_a_tampered_record_is_refused(archive):
    found = sfr.resolve_parent_fish(archive, fetch=_fetcher())
    root = zarr.open_group(str(archive), mode="r+", use_consolidated=False)
    run = root[sfr.RUNS_PATH][f"subject_fish_resolution_{found.resolution_sha256[:16]}"]
    record = dict(run.attrs[sfr.RECORD_ATTR])
    record["places"] = [{**record["places"][0], "fish_id": Z6}]
    run.attrs[sfr.RECORD_ATTR] = record
    with pytest.raises(sfr.SubjectFishResolutionError, match="digest"):
        sfr.current_resolution(zarr.open_group(str(archive), mode="r", use_consolidated=False))


def test_a_half_written_run_is_refused(archive):
    root = zarr.open_group(str(archive), mode="r+", use_consolidated=False)
    root.require_group(sfr.RUNS_PATH)
    with pytest.raises(sfr.SubjectFishResolutionError, match="no selected complete run"):
        sfr.current_resolution(root)


# ------------------------------------------- reading the sealed link back


class _Reader:
    """Stands in for the verified unified reference (no sealed v4 H5 exists yet)."""

    reference_sha256 = "cd" * 32

    def __init__(self, snapshot, observation_context_id):
        self.snapshot, self.observation_context_id = snapshot, observation_context_id

    def read_json(self, path):
        from fisheye.shared.unified_h5.citrus_subject_snapshot import SNAPSHOT_PATH

        if path == SNAPSHOT_PATH:
            return self.snapshot
        return {"observation_context_id": self.observation_context_id}

    def typed_attributes(self, path):
        return {}


def _stored_parent(tmp_path, monkeypatch, *, snapshot, observation_context_id=REF, reference="collected"):
    from tests.unit.fisheye.test_zebrobot_subject_reference import COLLECTED, NOT_COLLECTED

    from fisheye.utils import import_recording_analysis

    recording_dir = tmp_path / "rec"
    zarr_path = recording_dir / "zarr" / "rec_analysis.zarr"
    zarr.open_group(str(zarr_path), mode="w")
    manifest = {"camera_id": "2010095"}
    if reference is not None:
        manifest["zebrobot_subject_reference"] = COLLECTED if reference == "collected" else NOT_COLLECTED
    (recording_dir / "recording_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(import_recording_analysis, "admitted_unified_native_run", lambda path: "unified_run")
    monkeypatch.setattr(sfr, "open_unified_source",
                        lambda root, run_name: _Reader(snapshot, observation_context_id))
    return zarr_path


def test_the_sealed_link_is_read_with_its_base_url(tmp_path, monkeypatch):
    zarr_path = _stored_parent(tmp_path, monkeypatch, snapshot=_snapshot())
    source = sfr.sealed_link_source(zarr_path)
    assert source.sealed.recording_ref == REF and source.sealed.fish_id == Z5
    assert (source.native_run, source.unified_reference_sha256) == ("unified_run", "cd" * 32)
    assert source.base_url == "http://delahantyj-ws1.hhmi.org"


@pytest.mark.parametrize("reference", ["not_collected", None])
def test_without_a_collected_reference_there_is_no_base_url(tmp_path, monkeypatch, reference):
    zarr_path = _stored_parent(tmp_path, monkeypatch, snapshot=_snapshot(), reference=reference)
    assert sfr.sealed_link_source(zarr_path).base_url is None


def test_a_link_naming_another_recording_is_refused(tmp_path, monkeypatch):
    from fisheye.shared.unified_h5 import UnifiedH5ContractError

    zarr_path = _stored_parent(tmp_path, monkeypatch, snapshot=_snapshot(),
                               observation_context_id="obsctx_" + "00" * 32)
    with pytest.raises(UnifiedH5ContractError, match="usage_link_recording_ref"):
        sfr.sealed_link_source(zarr_path)


@pytest.mark.parametrize("snapshot", [{"schema_version": 4, "usage_link_request": None}, {"schema_version": 3}])
def test_a_snapshot_without_a_v4_link_has_no_source(tmp_path, monkeypatch, snapshot):
    zarr_path = _stored_parent(tmp_path, monkeypatch, snapshot=snapshot)
    assert sfr.sealed_link_source(zarr_path) is None


def test_a_parent_without_a_unified_run_has_no_source(tmp_path, monkeypatch):
    from fisheye.utils import import_recording_analysis

    zarr_path = _stored_parent(tmp_path, monkeypatch, snapshot=_snapshot())
    monkeypatch.setattr(import_recording_analysis, "admitted_unified_native_run", lambda path: None)
    assert sfr.sealed_link_source(zarr_path) is None


def test_a_dry_run_reports_and_writes_nothing(archive):
    result = sfr.dry_run_parent_fish(archive, fetch=_fetcher(link_body=_link(_correction())))
    assert result["outcome"] == "would_write" and result["record"]["places"][0]["fish_id"] == Z6
    assert _current(archive) is None
    sfr.resolve_parent_fish(archive, fetch=_fetcher(link_body=_link(_correction())))
    again = sfr.dry_run_parent_fish(archive, fetch=_fetcher(link_body=_link(_correction())))
    assert again["outcome"] == "would_keep"


def test_a_dry_run_reports_a_refused_correction(archive):
    bad = _correction(recorded_fish_id=Z6)
    assert sfr.dry_run_parent_fish(archive, fetch=_fetcher(link_body=_link(bad)))["outcome"] == "refused"


def test_the_command_is_a_dry_run_unless_asked_to_write(archive, monkeypatch, capsys):
    monkeypatch.setattr(sfr, "http_fetch", _fetcher(link_body=_link(_correction())))
    assert sfr.main([str(archive)]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "would_write"
    assert _current(archive) is None
    assert sfr.main([str(archive), "--write"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == sfr.OUTCOME_RESOLVED
    assert _current(archive).effective_fish_ids() == (Z6,)
