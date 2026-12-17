"""Per-recording effective fish, from MetaZebrobot corrections to the sealed link.

docs/design/2026-11-30-mzb-correction-intake. MetaZebrobot owns corrections
(agent-contracts #145); Palette reads them for a parent's sealed Citrus v4
usage link (``fisheye.shared.zebrobot_usage_link_correction``) and records the
answer in the archive as an immutable run under
``analysis/subject_fish_resolution_runs``. The sealed H5, the as-recorded
subject record and the import receipt are never changed.

Each run's record holds the sealed link it binds to, and per place (the link's
own fish and each sealed member) the sealed fish, the effective fish and the
served correction. The record's digest names the run. A later resolution with
different content is a new run that names the one before it
(``supersedes_resolution``); a resolution whose content is unchanged writes
nothing. The selected run (``latest_complete``) is the current answer.

Classification: scientific identity change, additive (an analysis run is
added; nothing that exists is rewritten).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping

from fisheye.shared.json_safety import strict_json_dumps
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.source_recording_identity import load_strict_json_object
from fisheye.shared.unified_h5.citrus_subject_snapshot import (
    SNAPSHOT_PATH as CITRUS_SNAPSHOT_PATH,
    check_usage_link_recording_ref,
)
from fisheye.shared.unified_h5 import UnifiedH5ContractError
from fisheye.shared.unified_h5.reference import open_unified_source
from fisheye.shared.zarr_helpers import consolidate_metadata_capture_expected_warnings
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    is_run_selector_eligible,
    mark_run_complete,
    mark_run_started,
    note_pending_latest,
    require_runs_parent,
    resolve_latest_complete_run_group,
)
from fisheye.shared.zebrobot_subject_reference import (
    MZB_PIN,
    Fetch,
    ZebrobotUnavailable,
    consumer_schema_matches_pin,
    http_fetch,
    validate_subject_reference,
)
from fisheye.shared.zebrobot_usage_link_correction import (
    ResolvedUsageLink,
    SealedUsageLink,
    resolve_usage_link_corrections,
)

RUNS = "subject_fish_resolution_runs"
RUNS_PATH = f"analysis/{RUNS}"
SCHEMA_ID = "palette.subject_fish_resolution.v1"
SCHEMA_VERSION = 1
RECORD_ATTR = "subject_fish_resolution"
SHA256_ATTR = "subject_fish_resolution_sha256"
SERVICE_ATTR = "metazebrobot_service"

OUTCOME_NO_LINK = "no_link"
OUTCOME_RESOLVED = "resolved"
OUTCOME_UNRESOLVED = "unresolved"


class SubjectFishResolutionError(ValueError):
    """An archive's resolution run is malformed or half-written (operator)."""


@dataclass(frozen=True)
class SealedLinkSource:
    """A parent's sealed usage link and where to ask about it."""

    sealed: SealedUsageLink
    native_run: str
    unified_reference_sha256: str
    base_url: str | None


@dataclass(frozen=True)
class CurrentResolution:
    record: dict[str, Any]
    sha256: str
    run_name: str

    def effective_fish_ids(self) -> tuple[str, ...]:
        """Known effective fish, in place order (unknown places name none)."""

        return tuple(
            str(place["fish_id"]) for place in self.record["places"] if place["fish_id"] is not None
        )


@dataclass(frozen=True)
class ParentFishResolution:
    """What resolving one parent found. ``effective_fish`` is set when resolved."""

    outcome: str
    reason: str
    effective_fish: tuple[str, ...] | None = None
    resolution_sha256: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "reason": self.reason,
            "effective_fish": None if self.effective_fish is None else list(self.effective_fish),
            "resolution_sha256": self.resolution_sha256,
        }


def record_sha256(record: Mapping[str, Any]) -> str:
    return sha256(strict_json_dumps(record).encode("utf-8")).hexdigest()


def _base_url(recording_dir: Path) -> str | None:
    """MetaZebrobot base URL from the parent's sealed Orange subject reference."""

    manifest = load_strict_json_object(recording_dir / "recording_manifest.json")
    reference = manifest.get("zebrobot_subject_reference")
    if reference is None:
        return None
    validated = validate_subject_reference(reference, str(manifest.get("camera_id")))
    zebrobot = validated.get("zebrobot")
    if not isinstance(zebrobot, Mapping) or not zebrobot.get("base_url"):
        return None
    return str(zebrobot["base_url"])


def sealed_link_source(zarr_path: Path) -> SealedLinkSource | None:
    """The admitted v4 snapshot's sealed usage link, or None when it seals none.

    Read back through the verified unified reference, and the link's
    ``recording_ref`` is checked against the file's own identity again, as
    import admission did.
    """

    import zarr

    from fisheye.utils.import_recording_analysis import (
        _sealed_recording_refs,
        admitted_unified_native_run,
    )

    zarr_path = Path(zarr_path)
    native_run = admitted_unified_native_run(zarr_path)
    if native_run is None:
        return None
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    source = open_unified_source(root, run_name=native_run)
    try:
        snapshot = source.read_json(CITRUS_SNAPSHOT_PATH)
    except UnifiedH5ContractError as exc:
        if "unified_dataset_not_admitted" not in str(exc):
            raise
        return None
    if not isinstance(snapshot, Mapping):
        return None
    sealed = SealedUsageLink.from_snapshot(snapshot)
    if sealed is None:
        return None
    check_usage_link_recording_ref(snapshot, **_sealed_recording_refs(source))
    return SealedLinkSource(
        sealed=sealed,
        native_run=native_run,
        unified_reference_sha256=str(source.reference_sha256),
        base_url=_base_url(zarr_path.parent.parent),
    )


def _service(base_url: str, fetch: Fetch) -> dict[str, Any]:
    status, body = fetch(f"{base_url.rstrip('/')}/version")
    if status != 200 or not isinstance(body, Mapping):
        raise ZebrobotUnavailable(f"zebrobot /version returned HTTP {status}")
    served = body.get("consumer_schema_sha256")
    return {
        "zebrobot_base_url": base_url,
        "service_commit": body.get("service_commit"),
        "service_commit_dirty": body.get("service_commit_dirty"),
        "consumer_schema_sha256": served,
        "consumer_schema_matches_pin": consumer_schema_matches_pin(served),
        "consumer_pin": dict(MZB_PIN),
    }


def build_resolution_record(
    source: SealedLinkSource, resolved: ResolvedUsageLink, *, supersedes: str | None
) -> dict[str, Any]:
    sealed = source.sealed
    return {
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "status": resolved.status,
        "usage_link": {
            "recording_ref": sealed.recording_ref,
            "ref_kind": sealed.ref_kind,
            "dish_id": sealed.dish_id,
            "fish_id": sealed.fish_id,
            "fish_revision": sealed.fish_revision,
            "members": [
                {"fish_id": member.fish_id, "fish_revision": member.fish_revision}
                for member in sealed.members
            ],
        },
        "native_run": source.native_run,
        "unified_reference_sha256": source.unified_reference_sha256,
        "places": [
            {
                "member": place.member,
                "sealed_fish_id": place.sealed_fish_id,
                "sealed_fish_revision": place.sealed_fish_revision,
                "fish_id": place.fish_id,
                "fish_revision": place.fish_revision,
                "dish_id": place.dish_id,
                "unit_id": place.unit_id,
                "source": place.source,
                "correction": place.correction,
            }
            for place in resolved.places
        ],
        "supersedes_resolution": supersedes,
    }


def _validate_record(record: Any, digest: str) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise SubjectFishResolutionError("resolution run has no record")
    record = dict(record)
    if record.get("schema_id") != SCHEMA_ID or record.get("schema_version") != SCHEMA_VERSION:
        raise SubjectFishResolutionError("resolution record schema")
    if record_sha256(record) != digest:
        raise SubjectFishResolutionError("resolution record digest mismatch")
    if not isinstance(record.get("places"), list):
        raise SubjectFishResolutionError("resolution record places")
    return record


def current_resolution(root: Any) -> CurrentResolution | None:
    """The selected resolution of an archive, or None when it has none."""

    analysis = root.get("analysis")
    parent = analysis.get(RUNS) if analysis is not None else None
    if parent is None:
        return None
    run_name, run = resolve_latest_complete_run_group(parent, legacy_default=False)
    if run_name is None or run is None:
        raise SubjectFishResolutionError(f"{RUNS_PATH} exists but has no selected complete run")
    digest = str(run.attrs.get(SHA256_ATTR) or "")
    return CurrentResolution(_validate_record(run.attrs.get(RECORD_ATTR), digest), digest, run_name)


def _content(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "supersedes_resolution"}


def publish_resolution(
    zarr_path: Path,
    source: SealedLinkSource,
    resolved: ResolvedUsageLink,
    *,
    service: Mapping[str, Any],
    resolved_at_utc: str,
) -> CurrentResolution:
    """Add the resolution as a new run unless the current one says the same."""

    import zarr

    root = zarr.open_group(str(zarr_path), mode="r+", use_consolidated=False)
    current = current_resolution(root)
    record = build_resolution_record(
        source, resolved, supersedes=None if current is None else current.sha256
    )
    if current is not None and _content(current.record) == _content(record):
        return current
    digest = record_sha256(record)
    run_name = f"subject_fish_resolution_{digest[:16]}"
    parent = require_runs_parent(root.require_group("analysis"), RUNS)
    if run_name in parent:
        existing = parent[run_name]
        if not (
            is_run_complete_in_parent(parent, existing, legacy_default=False)
            and is_run_selector_eligible(existing)
        ):
            raise SubjectFishResolutionError(f"{RUNS_PATH}/{run_name} exists but is not complete")
        _validate_record(existing.attrs.get(RECORD_ATTR), str(existing.attrs.get(SHA256_ATTR) or ""))
        parent.attrs["latest_complete"] = run_name
        parent.attrs["latest"] = run_name
    else:
        run = parent.create_group(run_name)
        mark_run_started(run, run_name=run_name, stage="subject_fish_resolution")
        note_pending_latest(parent, run_name)
        run.attrs.update({
            "stage_selector_eligible": False,
            "schema_id": SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            RECORD_ATTR: record,
            SHA256_ATTR: digest,
            SERVICE_ATTR: dict(service),
            "resolved_at_utc": resolved_at_utc,
            "immutable": True,
        })
        _validate_record(run.attrs[RECORD_ATTR], str(run.attrs[SHA256_ATTR]))
        run.attrs["stage_selector_eligible"] = True
        mark_run_complete(
            run,
            parent_group=parent,
            run_name=run_name,
            run_provenance=build_writer_run_provenance(
                command="subject_fish_resolution:publish_resolution",
                params={"schema_id": SCHEMA_ID, "record_sha256": digest,
                        "resolved_at_utc": resolved_at_utc},
                input_run_ids={"stimulus_runs": source.native_run},
                input_artifacts=[{"kind": "metazebrobot_usage_link", **dict(service),
                                  "recording_ref": source.sealed.recording_ref}],
            ),
        )
    # The archive was published consolidated: publish the new generation too.
    consolidate_metadata_capture_expected_warnings(zarr_path)
    published = current_resolution(zarr.open_group(str(zarr_path), mode="r", use_consolidated=True))
    if published is None or published.sha256 != digest:
        raise SubjectFishResolutionError("consolidated metadata does not select the new resolution")
    return published


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def resolve_parent_fish(zarr_path: Path, *, fetch: Fetch | None = None) -> ParentFishResolution:
    """Ask MetaZebrobot about one parent's sealed link and record the answer.

    ``unresolved`` (MetaZebrobot unreachable, or no base URL) never raises:
    the caller decides whether that blocks. ``UsageLinkCorrectionRefused``
    (served values contradict the sealed ones) propagates.
    """

    fetch = fetch or http_fetch
    source = sealed_link_source(Path(zarr_path))
    if source is None:
        return ParentFishResolution(OUTCOME_NO_LINK, "the parent seals no usage link")
    if source.base_url is None:
        return ParentFishResolution(OUTCOME_UNRESOLVED, "no MetaZebrobot base URL is recorded")
    try:
        service = _service(source.base_url, fetch)
        resolved = resolve_usage_link_corrections(source.sealed, base_url=source.base_url, fetch=fetch)
    except ZebrobotUnavailable as exc:
        return ParentFishResolution(OUTCOME_UNRESOLVED, str(exc))
    current = publish_resolution(
        Path(zarr_path), source, resolved, service=service, resolved_at_utc=_utc_now()
    )
    return ParentFishResolution(
        OUTCOME_RESOLVED, resolved.status, current.effective_fish_ids(), current.sha256
    )


def dry_run_parent_fish(zarr_path: Path, *, fetch: Fetch | None = None) -> dict[str, Any]:
    """What resolving a parent would record, without writing anything."""

    from fisheye.shared.zebrobot_usage_link_correction import UsageLinkCorrectionRefused

    source = sealed_link_source(Path(zarr_path))
    if source is None:
        return {"outcome": OUTCOME_NO_LINK}
    if source.base_url is None:
        return {"outcome": OUTCOME_UNRESOLVED, "reason": "no MetaZebrobot base URL is recorded"}
    try:
        resolved = resolve_usage_link_corrections(
            source.sealed, base_url=source.base_url, fetch=fetch or http_fetch
        )
    except ZebrobotUnavailable as exc:
        return {"outcome": OUTCOME_UNRESOLVED, "reason": str(exc)}
    except UsageLinkCorrectionRefused as exc:
        return {"outcome": "refused", "reason": str(exc)}
    import zarr

    current = current_resolution(zarr.open_group(str(zarr_path), mode="r", use_consolidated=False))
    record = build_resolution_record(source, resolved, supersedes=None if current is None else current.sha256)
    unchanged = current is not None and _content(current.record) == _content(record)
    return {"outcome": "would_keep" if unchanged else "would_write", "record": record}


def main(argv: list[str] | None = None) -> int:
    """Resolve already-imported parents (e.g. before a registry reconcile).

    Dry run by default: prints what each archive would record. ``--write``
    adds the resolution runs. Registry rows follow at the next refresh.
    """

    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(prog="python -m fisheye.utils.subject_fish_resolution")
    parser.add_argument("zarr_paths", nargs="+", type=Path)
    parser.add_argument("--write", action="store_true", help="Add the resolution runs (default: dry run).")
    args = parser.parse_args(argv)
    for zarr_path in args.zarr_paths:
        if args.write:
            result = resolve_parent_fish(zarr_path).to_json()
        else:
            result = dry_run_parent_fish(zarr_path)
        json.dump({"zarr_path": str(zarr_path), "write": args.write, **result}, sys.stdout, sort_keys=True)
        sys.stdout.write("\n")
    return 0


__all__ = [
    "CurrentResolution",
    "OUTCOME_NO_LINK",
    "OUTCOME_RESOLVED",
    "OUTCOME_UNRESOLVED",
    "ParentFishResolution",
    "RUNS_PATH",
    "SCHEMA_ID",
    "SealedLinkSource",
    "SubjectFishResolutionError",
    "build_resolution_record",
    "current_resolution",
    "dry_run_parent_fish",
    "publish_resolution",
    "record_sha256",
    "resolve_parent_fish",
    "sealed_link_source",
]


if __name__ == "__main__":
    raise SystemExit(main())
