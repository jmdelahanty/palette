"""MetaZebrobot usage-link corrections, read against the sealed Citrus v4 link."""

from __future__ import annotations

import copy

import pytest

from fisheye.shared import zebrobot_usage_link_correction as ulc
from fisheye.shared.zebrobot_subject_reference import ZebrobotUnavailable

BASE = "http://delahantyj-ws1.hhmi.org"
REF = "obsctx_" + "3f" * 32
Z5 = "5a50397a-55fc-4c5b-931f-221d679e96ad"
Z6 = "a21ac2c1-6f7c-45e6-9ce8-bfaadf7398db"
M1 = "11111111-1111-4111-8111-111111111111"
M2 = "22222222-2222-4222-8222-222222222222"


def _snapshot(*, fish_id=Z5, fish_revision=2, members=None):
    body = {
        "recording_ref": REF, "ref_kind": "observation_context",
        "recording_id": "2026_11_06_15_48_57", "dish_id": "19498_4",
        "fish_id": fish_id, "fish_revision": fish_revision, "unit_id": None,
        "subject_count": 1 if fish_id else 2, "rig_id": "omnifin0",
        "arena_id": "arena_3", "started_at": "2026-11-06T20:48:57Z",
    }
    if members is not None:
        body["members"] = members
    return {"schema_version": 4, "usage_link_request": {"method": "POST", "path": "/usage-links", "body": body}}


def _served(sealed_snapshot, *, correction=None, members=None):
    body = sealed_snapshot["usage_link_request"]["body"]
    return {
        "recording_ref": body["recording_ref"], "ref_kind": body["ref_kind"],
        "dish_id": body["dish_id"], "fish_id": body["fish_id"],
        "fish_revision": body["fish_revision"], "correction": correction,
        "members": members if members is not None else [
            {"fish_id": m["fish_id"], "fish_revision": m["fish_revision"], "flag": None, "correction": None}
            for m in body.get("members") or []
        ],
    }


def _correction(**changes):
    record = {
        "id": 1, "recording_ref": REF, "member_fish_id": None,
        "recorded_fish_id": Z5, "recorded_fish_revision": 2,
        "fish_id": Z6, "fish_revision": 2, "dish_id": "19498_4", "unit_id": "19498_4:C2",
        "supersedes": None, "attested_by": "delahantyj",
        "evidence": "Jeremy: arena_3 held Z6", "corrected_at": "2026-11-30T22:20:01.123456Z",
    }
    record.update(changes)
    return record


def _fetch(status, body):
    seen = []

    def fetch(url):
        seen.append(url)
        return status, copy.deepcopy(body)

    fetch.seen = seen
    return fetch


def test_no_correction_keeps_the_sealed_fish():
    snap = _snapshot()
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    resolved = ulc.apply_usage_link_corrections(sealed, _served(snap))
    (place,) = resolved.places
    assert (place.fish_id, place.source, place.source_label) == (Z5, "sealed", "sealed")
    assert resolved.effective_fish_ids() == (Z5,)


def test_correction_names_the_effective_fish_and_keeps_the_sealed_one():
    snap = _snapshot()
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    resolved = ulc.apply_usage_link_corrections(sealed, _served(snap, correction=_correction()))
    (place,) = resolved.places
    assert (place.sealed_fish_id, place.fish_id, place.unit_id) == (Z5, Z6, "19498_4:C2")
    assert place.source == ulc.SOURCE_CORRECTION
    assert place.source_label == "corrected per MetaZebrobot correction 1"
    assert resolved.effective_fish_ids() == (Z6,)


def test_fish_unknown_leaves_no_effective_individual():
    snap = _snapshot()
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    unknown = _correction(fish_id=None, fish_revision=None, unit_id=None)
    (place,) = ulc.apply_usage_link_corrections(sealed, _served(snap, correction=unknown)).places
    assert place.fish_id is None and place.sealed_fish_id == Z5 and place.dish_id == "19498_4"


def test_member_corrections_apply_per_member():
    members = [{"fish_id": M1, "fish_revision": 1}, {"fish_id": M2, "fish_revision": 3}]
    snap = _snapshot(fish_id=None, fish_revision=None, members=members)
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    corrected = _correction(member_fish_id=M2, recorded_fish_id=M2, recorded_fish_revision=3)
    served = _served(snap, members=[
        {"fish_id": M1, "fish_revision": 1, "flag": None, "correction": None},
        {"fish_id": M2, "fish_revision": 3, "flag": None, "correction": corrected},
    ])
    resolved = ulc.apply_usage_link_corrections(sealed, served)
    assert [(p.member, p.sealed_fish_id, p.fish_id) for p in resolved.places] == [(True, M1, M1), (True, M2, Z6)]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"recording_ref": "obsctx_" + "00" * 32}, "another recording_ref"),
        ({"member_fish_id": M1}, "another place"),
        ({"recorded_fish_id": Z6}, "did not seal"),
        ({"recorded_fish_revision": 3}, "did not seal"),
        ({"fish_id": None}, "unknown but names"),
        ({"fish_revision": None}, "without its revision"),
        ({"dish_id": ""}, "dish_id"),
        ({"supersedes": 1}, "supersedes"),
        ({"attested_by": ""}, "attested_by"),
        ({"corrected_at": "2026-11-30T22:20:01Z"}, "corrected_at"),
        ({"id": 0}, "id"),
    ],
)
def test_a_correction_that_does_not_bind_is_refused(changes, message):
    snap = _snapshot()
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    with pytest.raises(ulc.UsageLinkCorrectionRefused, match=message):
        ulc.apply_usage_link_corrections(sealed, _served(snap, correction=_correction(**changes)))


def test_a_served_link_that_differs_from_the_sealed_body_is_refused():
    snap = _snapshot()
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    served = _served(snap)
    served["fish_id"] = Z6
    with pytest.raises(ulc.UsageLinkCorrectionRefused, match="differs from the sealed body"):
        ulc.apply_usage_link_corrections(sealed, served)


def test_served_members_must_be_the_sealed_members():
    snap = _snapshot(fish_id=None, fish_revision=None, members=[{"fish_id": M1, "fish_revision": 1}])
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    with pytest.raises(ulc.UsageLinkCorrectionRefused, match="members differ"):
        ulc.apply_usage_link_corrections(sealed, _served(snap, members=[]))


def test_resolve_fetches_by_the_sealed_recording_ref():
    snap = _snapshot()
    sealed = ulc.SealedUsageLink.from_snapshot(snap)
    fetch = _fetch(200, _served(snap, correction=_correction()))
    resolved = ulc.resolve_usage_link_corrections(sealed, base_url=BASE + "/", fetch=fetch)
    assert fetch.seen == [f"{BASE}/usage-links/{REF}"]
    assert resolved.status == ulc.LINK_SERVED and resolved.effective_fish_ids() == (Z6,)


def test_link_not_found_keeps_every_place_sealed():
    sealed = ulc.SealedUsageLink.from_snapshot(_snapshot())
    fetch = _fetch(404, {"detail": {"error": "usage_link_not_found"}})
    resolved = ulc.resolve_usage_link_corrections(sealed, base_url=BASE, fetch=fetch)
    assert resolved.status == ulc.LINK_NOT_FOUND and resolved.effective_fish_ids() == (Z5,)


@pytest.mark.parametrize("status, body", [(404, {"detail": {"error": "fish_not_found"}}), (422, None)])
def test_other_errors_are_refused(status, body):
    sealed = ulc.SealedUsageLink.from_snapshot(_snapshot())
    with pytest.raises(ulc.UsageLinkCorrectionRefused):
        ulc.resolve_usage_link_corrections(sealed, base_url=BASE, fetch=_fetch(status, body))


def test_unavailable_propagates_for_retry():
    sealed = ulc.SealedUsageLink.from_snapshot(_snapshot())

    def fetch(url):
        raise ZebrobotUnavailable("zebrobot 503")

    with pytest.raises(ZebrobotUnavailable):
        ulc.resolve_usage_link_corrections(sealed, base_url=BASE, fetch=fetch)


def test_snapshot_without_a_link_has_nothing_to_resolve():
    assert ulc.SealedUsageLink.from_snapshot({"schema_version": 4, "usage_link_request": None}) is None
    assert ulc.SealedUsageLink.from_snapshot({"schema_version": 3}) is None
