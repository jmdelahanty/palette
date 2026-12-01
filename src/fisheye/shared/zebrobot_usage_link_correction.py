"""MetaZebrobot usage-link corrections, read for a sealed Citrus v4 link.

MetaZebrobot owns corrections (agent-contracts #145,
``citrus-palette/subject_identity_v4_2026-10-14.md`` "Corrections:
MetaZebrobot owns them"). A correction says that a usage link's fish, or one
of its sealed members, was really another fish, or that it can't be known.
Palette never writes a correction and never rewrites the sealed link: it
reads ``GET /usage-links/{recording_ref}`` and reports, for each place (the
link's own fish and each sealed member), the effective fish beside the
sealed one and where the answer came from.

A correction is applied only when it binds to the sealed values: same
``recording_ref``, the same place, and ``recorded_fish_id`` and
``recorded_fish_revision`` equal to what the file sealed. Anything else is
refused, never applied. The caller passes a ``recording_ref`` that admission
has already checked against the file's digest-covered identity
(``check_usage_link_recording_ref``).

This module does no I/O beyond the injected fetch and changes no intake
behavior on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping
from urllib.parse import quote

from fisheye.shared.zebrobot_subject_reference import (
    Fetch,
    SubjectReferenceError,
    http_fetch,
)

SOURCE_SEALED = "sealed"
SOURCE_CORRECTION = "metazebrobot_correction"
LINK_SERVED = "served"
LINK_NOT_FOUND = "link_not_found"
_CORRECTED_AT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")


class UsageLinkCorrectionRefused(SubjectReferenceError):
    """MetaZebrobot served a link or correction that contradicts the sealed link."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise UsageLinkCorrectionRefused(message)


def _optional_revision(value: Any, label: str) -> int | None:
    _require(value is None or (type(value) is int and value >= 1), f"invalid {label}")
    return value


@dataclass(frozen=True)
class SealedPlace:
    """One fish the sealed link names: its own fish, or one sealed member."""

    member: bool
    fish_id: str
    fish_revision: int | None


@dataclass(frozen=True)
class SealedUsageLink:
    """The parts of a sealed ``usage_link_request`` body corrections bind to."""

    recording_ref: str
    ref_kind: str
    dish_id: str
    fish_id: str | None
    fish_revision: int | None
    members: tuple[SealedPlace, ...]

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "SealedUsageLink | None":
        """The admitted v4 snapshot's sealed link, or None when it seals none."""

        link = snapshot.get("usage_link_request") if snapshot.get("schema_version") == 4 else None
        if not link:
            return None
        body = link["body"]
        members = tuple(
            SealedPlace(True, str(item["fish_id"]), item.get("fish_revision"))
            for item in body.get("members") or ()
        )
        return cls(
            recording_ref=str(body["recording_ref"]),
            ref_kind=str(body["ref_kind"]),
            dish_id=str(body["dish_id"]),
            fish_id=body.get("fish_id"),
            fish_revision=body.get("fish_revision"),
            members=members,
        )

    def places(self) -> tuple[SealedPlace, ...]:
        own = () if self.fish_id is None else (SealedPlace(False, self.fish_id, self.fish_revision),)
        return own + self.members


@dataclass(frozen=True)
class EffectiveFish:
    """The fish a place names after corrections, beside what was sealed.

    ``fish_id`` None with ``source`` ``metazebrobot_correction`` means the
    fish is unknown: the arena has no effective individual for that place.
    """

    member: bool
    sealed_fish_id: str
    sealed_fish_revision: int | None
    fish_id: str | None
    fish_revision: int | None
    dish_id: str
    unit_id: str | None
    source: str
    correction: dict[str, Any] | None

    @property
    def source_label(self) -> str:
        if self.correction is None:
            return SOURCE_SEALED
        return f"corrected per MetaZebrobot correction {self.correction['id']}"


@dataclass(frozen=True)
class ResolvedUsageLink:
    """Effective fish for every place of one sealed link.

    ``status`` is ``link_not_found`` when MetaZebrobot has no such link (no
    correction can exist; every place stays sealed and the link is retried at
    reconcile).
    """

    status: str
    recording_ref: str
    places: tuple[EffectiveFish, ...]

    def effective_fish_ids(self) -> tuple[str, ...]:
        """Known effective fish, in place order (unknown places are omitted)."""

        return tuple(place.fish_id for place in self.places if place.fish_id is not None)


def _sealed(place: SealedPlace, dish_id: str) -> EffectiveFish:
    return EffectiveFish(
        member=place.member, sealed_fish_id=place.fish_id,
        sealed_fish_revision=place.fish_revision, fish_id=place.fish_id,
        fish_revision=place.fish_revision, dish_id=dish_id, unit_id=None,
        source=SOURCE_SEALED, correction=None,
    )


def _check_correction(
    correction: Any, *, sealed: SealedUsageLink, place: SealedPlace
) -> dict[str, Any]:
    label = f"correction for {'member ' + place.fish_id if place.member else 'the link fish'}"
    _require(isinstance(correction, Mapping), f"{label} is not an object")
    record = dict(correction)
    _require(type(record.get("id")) is int and record["id"] >= 1, f"{label} id")
    _require(record.get("recording_ref") == sealed.recording_ref, f"{label} names another recording_ref")
    _require(
        record.get("member_fish_id") == (place.fish_id if place.member else None),
        f"{label} names another place",
    )
    _require(
        record.get("recorded_fish_id") == place.fish_id
        and record.get("recorded_fish_revision") == place.fish_revision,
        f"{label} overrides values this file did not seal",
    )
    fish_id = record.get("fish_id")
    _require(fish_id is None or (isinstance(fish_id, str) and fish_id != ""), f"{label} fish_id")
    revision = _optional_revision(record.get("fish_revision"), f"{label} fish_revision")
    unit_id = record.get("unit_id")
    _require(unit_id is None or isinstance(unit_id, str), f"{label} unit_id")
    if fish_id is None:
        _require(revision is None and unit_id is None, f"{label} is unknown but names a revision or unit")
    else:
        _require(revision is not None, f"{label} names a fish without its revision")
    _require(isinstance(record.get("dish_id"), str) and record["dish_id"] != "", f"{label} dish_id")
    supersedes = record.get("supersedes")
    _require(
        supersedes is None or (type(supersedes) is int and 1 <= supersedes < record["id"]),
        f"{label} supersedes",
    )
    _require(isinstance(record.get("attested_by"), str) and record["attested_by"] != "", f"{label} attested_by")
    _require(isinstance(record.get("evidence"), str), f"{label} evidence")
    _require(
        isinstance(record.get("corrected_at"), str) and _CORRECTED_AT.match(record["corrected_at"]) is not None,
        f"{label} corrected_at",
    )
    return record


def _effective(place: SealedPlace, correction: Any, sealed: SealedUsageLink) -> EffectiveFish:
    if correction is None:
        return _sealed(place, sealed.dish_id)
    record = _check_correction(correction, sealed=sealed, place=place)
    return EffectiveFish(
        member=place.member, sealed_fish_id=place.fish_id,
        sealed_fish_revision=place.fish_revision, fish_id=record["fish_id"],
        fish_revision=record["fish_revision"], dish_id=record["dish_id"],
        unit_id=record["unit_id"], source=SOURCE_CORRECTION, correction=record,
    )


def apply_usage_link_corrections(
    sealed: SealedUsageLink, served: Mapping[str, Any]
) -> ResolvedUsageLink:
    """Check a served ``UsageLinkResponse`` against the sealed link and apply its corrections."""

    _require(isinstance(served, Mapping), "served usage link is not an object")
    _require(
        served.get("recording_ref") == sealed.recording_ref and served.get("ref_kind") == sealed.ref_kind,
        "served usage link names another recording",
    )
    # The link's top-level fields stay as sealed; a correction never edits them.
    _require(
        served.get("fish_id") == sealed.fish_id
        and served.get("fish_revision") == sealed.fish_revision
        and served.get("dish_id") == sealed.dish_id,
        "served usage link differs from the sealed body",
    )
    served_members = served.get("members") or []
    _require(isinstance(served_members, list), "served members is not a list")
    by_fish: dict[str, Mapping[str, Any]] = {}
    for item in served_members:
        _require(isinstance(item, Mapping) and isinstance(item.get("fish_id"), str), "served member")
        _require(item["fish_id"] not in by_fish, f"served member {item['fish_id']} repeated")
        by_fish[item["fish_id"]] = item
    sealed_members = {place.fish_id: place for place in sealed.members}
    _require(set(by_fish) == set(sealed_members), "served members differ from the sealed members")
    places = []
    if sealed.fish_id is not None:
        places.append(_effective(sealed.places()[0], served.get("correction"), sealed))
    else:
        _require(served.get("correction") is None, "served a link-level correction for a link that names no fish")
    for place in sealed.members:
        item = by_fish[place.fish_id]
        _require(item.get("fish_revision") == place.fish_revision, f"served member {place.fish_id} revision")
        places.append(_effective(place, item.get("correction"), sealed))
    return ResolvedUsageLink(LINK_SERVED, sealed.recording_ref, tuple(places))


def resolve_usage_link_corrections(
    sealed: SealedUsageLink, *, base_url: str, fetch: Fetch = http_fetch
) -> ResolvedUsageLink:
    """Fetch the link from MetaZebrobot and apply its corrections.

    Transport errors and 5xx raise ``ZebrobotUnavailable`` (retry later). A
    404 ``usage_link_not_found`` returns every place as sealed with status
    ``link_not_found``. Any other response is refused.
    """

    url = f"{base_url.rstrip('/')}/usage-links/{quote(sealed.recording_ref, safe='')}"
    status, body = fetch(url)
    if status == 404:
        detail = body.get("detail") if isinstance(body, Mapping) else None
        error = detail.get("error") if isinstance(detail, Mapping) else None
        _require(error == "usage_link_not_found", f"usage link lookup 404 {error!r}")
        return ResolvedUsageLink(
            LINK_NOT_FOUND, sealed.recording_ref,
            tuple(_sealed(place, sealed.dish_id) for place in sealed.places()),
        )
    _require(status == 200, f"usage link lookup returned HTTP {status}")
    return apply_usage_link_corrections(sealed, body)


__all__ = [
    "EffectiveFish",
    "LINK_NOT_FOUND",
    "LINK_SERVED",
    "ResolvedUsageLink",
    "SOURCE_CORRECTION",
    "SOURCE_SEALED",
    "SealedPlace",
    "SealedUsageLink",
    "UsageLinkCorrectionRefused",
    "apply_usage_link_corrections",
    "resolve_usage_link_corrections",
]
