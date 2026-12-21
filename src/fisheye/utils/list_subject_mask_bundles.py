"""List the subject-mask bundles of one analysis store, grouped by prediction set.

Read-only and metadata-only.  Every value comes from a group's own
``zarr.json`` (its direct attributes), never from a consolidated metadata
block and never from array data, so a bundle being published or activated
cannot be hidden by a stale consolidated view.  Groups are discovered by
listing directories.

Bundles are grouped by their raw member's logical content digest
(``members.raw.logical_content_digest``), so one prediction set published
under several raw run names (or referenced by several v6 bundles) appears
once.  "Active" is read from the root ``subject_mask_authority`` envelope
only; the per-bundle readiness flag is sticky (activation sets it and never
clears it) and is shown for information.  The derivation summary is read
from a v6 manifest; older bundles show ``not recorded (pre-v6)`` unless
``--read-sidecar`` reads the refined member's JSON source-validation sidecar
(the same verified read publication uses; no array is read).

Downstream runs are those whose own attributes name a bundle: subject-shape
runs (``source_subject_mask_bundle_id``), assignment-keypoint rebinding runs
(their manifest's ``subject_mask_source.bundle_id``) and, through the
subject-shape run they name, eye-angle runs.  This codebase has no separate
eye-geometry run family; eye geometry is read from subject-shape runs.

Usage::

    scripts/py -m fisheye.utils.list_subject_mask_bundles <analysis.zarr>
    scripts/py -m fisheye.utils.list_subject_mask_bundles <analysis.zarr> --json
    scripts/py -m fisheye.utils.list_subject_mask_bundles <analysis.zarr> \\
        --read-sidecar

To use one bundle, pass its id to the existing explicit-bundle options
(for example a subject-shape materialization's ``subject_mask_bundle_id``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

from fisheye.shared.zarr.subject_mask_bundle_publication import (
    SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR,
    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR,
    SUBJECT_MASK_BUNDLE_FAMILY,
    SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_BUNDLE_MEMBER_IMPORTED,
    SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR,
    read_subject_mask_refined_derivation_from_sidecar,
    validate_subject_mask_bundle_manifest,
)
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETED_AT_ATTR,
    RUN_COMPLETION_STATUS_ATTR,
)

LISTING_SCHEMA_ID = "palette.subject_mask.bundle_listing"
LISTING_SCHEMA_VERSION = 1
METADATA_READ_POLICY = "direct_group_zarr_json_attributes_only_no_arrays_v1"
NOT_RECORDED_PRE_V6 = "not recorded (pre-v6)"
_ROLE_ORDER = ("raw", "refined", "quality", "presentation_cache")
_SUBJECT_SHAPE_FAMILY = "analysis/subject_shape_runs"
_EYE_ANGLE_FAMILY = "analysis/eye_angle_runs"
_REBINDING_FAMILY = "subject_mask_assignment_keypoint_rebinding_runs"
_SUBJECT_SHAPE_BUNDLE_ATTR = "source_subject_mask_bundle_id"
_EYE_ANGLE_SUBJECT_SHAPE_ATTR = "source_subject_shape_run"
_FAMILY_SELECTOR_ATTRS = ("latest", "latest_complete", "authoritative_run")


def _metadata(path: Path) -> dict[str, Any] | None:
    """One group's own ``zarr.json``, or ``None`` when it is absent."""

    document_path = path / "zarr.json"
    if not document_path.is_file():
        return None
    value = json.loads(document_path.read_bytes())
    return value if isinstance(value, dict) else None


def _attributes(path: Path) -> dict[str, Any]:
    metadata = _metadata(path)
    attributes = metadata.get("attributes") if metadata is not None else None
    return dict(attributes) if isinstance(attributes, Mapping) else {}


def _child_groups(path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Child groups and their own attributes, by directory listing.

    Each child's ``zarr.json`` is read once; a child that is not a group
    (or has no metadata) is skipped.
    """

    if not path.is_dir():
        return []
    children: list[tuple[str, dict[str, Any]]] = []
    for child in sorted(path.iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        metadata = _metadata(child)
        if metadata is not None and metadata.get("node_type") == "group":
            attributes = metadata.get("attributes")
            children.append(
                (
                    child.name,
                    dict(attributes) if isinstance(attributes, Mapping) else {},
                )
            )
    return children


def _family_selectors(path: Path) -> dict[str, str]:
    attributes = _attributes(path)
    return {
        name: str(attributes[name])
        for name in _FAMILY_SELECTOR_ATTRS
        if isinstance(attributes.get(name), str)
    }


def _derivation_from_summary(summary: Mapping[str, Any]) -> dict[str, object]:
    refined = summary.get("refined")
    refined = refined if isinstance(refined, Mapping) else {}
    return {
        "source": "bundle_manifest_v6_derivation_summary",
        "finalization_method": refined.get("finalization_method"),
        "eye_assignment": refined.get("eye_assignment"),
        "common_scientific_authority_digest": refined.get(
            "common_scientific_authority_digest"
        ),
        "worker_producer_commits": summary.get("worker_producer_commits"),
    }


def _derivation_from_sidecar(archive: Path, refined_run_path: str) -> dict[str, object]:
    manifest = _attributes(archive / refined_run_path).get("run_manifest")
    if not isinstance(manifest, Mapping):
        return {"source": "refined_sidecar", "error": "refined run_manifest absent"}
    try:
        fields = read_subject_mask_refined_derivation_from_sidecar(archive, manifest)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        return {
            "source": "refined_sidecar",
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "source": "refined_sidecar",
        "finalization_method": fields.get("finalization_method"),
        "eye_assignment": fields.get("eye_assignment"),
        "common_scientific_authority_digest": fields.get(
            "common_scientific_authority_digest"
        ),
    }


def _downstream_runs(archive: Path) -> dict[str, list[dict[str, object]]]:
    """Downstream runs whose own attributes name a bundle, keyed by bundle id."""

    by_bundle: dict[str, list[dict[str, object]]] = {}
    shape_bundle: dict[str, str] = {}
    shape_parent = archive / _SUBJECT_SHAPE_FAMILY
    shape_selectors = _family_selectors(shape_parent)
    for run, attributes in _child_groups(shape_parent):
        bundle_id = attributes.get(_SUBJECT_SHAPE_BUNDLE_ATTR)
        if not isinstance(bundle_id, str) or not bundle_id:
            continue
        shape_bundle[run] = bundle_id
        by_bundle.setdefault(bundle_id, []).append(
            {
                "family": _SUBJECT_SHAPE_FAMILY,
                "run_id": run,
                "binding": _SUBJECT_SHAPE_BUNDLE_ATTR,
                "completion_status": attributes.get(RUN_COMPLETION_STATUS_ATTR),
                "stage_selector_eligible": attributes.get("stage_selector_eligible"),
                "family_selectors": sorted(
                    name for name, value in shape_selectors.items() if value == run
                ),
            }
        )
    angle_parent = archive / _EYE_ANGLE_FAMILY
    angle_selectors = _family_selectors(angle_parent)
    for run, attributes in _child_groups(angle_parent):
        shape_run = attributes.get(_EYE_ANGLE_SUBJECT_SHAPE_ATTR)
        bundle_id = shape_bundle.get(str(shape_run)) if shape_run else None
        if bundle_id is None:
            continue
        by_bundle.setdefault(bundle_id, []).append(
            {
                "family": _EYE_ANGLE_FAMILY,
                "run_id": run,
                "binding": f"{_EYE_ANGLE_SUBJECT_SHAPE_ATTR}={shape_run}",
                "completion_status": attributes.get(RUN_COMPLETION_STATUS_ATTR),
                "stage_selector_eligible": attributes.get("stage_selector_eligible"),
                "family_selectors": sorted(
                    name for name, value in angle_selectors.items() if value == run
                ),
            }
        )
    rebinding_parent = archive / _REBINDING_FAMILY
    for run, attributes in _child_groups(rebinding_parent):
        manifest = attributes.get("run_manifest")
        payload = manifest.get("payload") if isinstance(manifest, Mapping) else None
        source = (
            payload.get("subject_mask_source") if isinstance(payload, Mapping) else None
        )
        bundle_id = source.get("bundle_id") if isinstance(source, Mapping) else None
        if not isinstance(bundle_id, str) or not bundle_id:
            continue
        by_bundle.setdefault(bundle_id, []).append(
            {
                "family": _REBINDING_FAMILY,
                "run_id": run,
                "binding": "run_manifest.payload.subject_mask_source.bundle_id",
                "completion_status": attributes.get(RUN_COMPLETION_STATUS_ATTR),
                "stage_selector_eligible": attributes.get("stage_selector_eligible"),
                "family_selectors": [],
            }
        )
    return by_bundle


def _member_records(
    archive: Path,
    payload: Mapping[str, Any],
) -> list[dict[str, object]]:
    members = payload.get("members")
    members = members if isinstance(members, Mapping) else {}
    acquisition = payload.get("member_acquisition")
    records: list[dict[str, object]] = []
    for role in (*_ROLE_ORDER, *sorted(set(members) - set(_ROLE_ORDER))):
        member = members.get(role)
        if not isinstance(member, Mapping):
            continue
        run_path = str(member.get("run_path") or "")
        persisted = _attributes(archive / run_path) if run_path else {}
        persisted_manifest = persisted.get("run_manifest")
        records.append(
            {
                "role": role,
                "run_id": member.get("run_id"),
                "run_path": run_path,
                "acquisition": (
                    acquisition.get(role)
                    if isinstance(acquisition, Mapping)
                    else SUBJECT_MASK_BUNDLE_MEMBER_IMPORTED
                ),
                "acquisition_recorded": isinstance(acquisition, Mapping),
                "manifest_payload_digest": member.get("manifest_payload_digest"),
                "logical_content_digest": member.get("logical_content_digest"),
                "present": bool(persisted),
                "persisted_manifest_matches": bool(
                    isinstance(persisted_manifest, Mapping)
                    and persisted_manifest.get("payload_digest")
                    == member.get("manifest_payload_digest")
                ),
            }
        )
    return records


def list_subject_mask_bundles(
    analysis_zarr: Path,
    *,
    read_sidecar: bool = False,
) -> dict[str, object]:
    """Return the bundle listing document of one analysis store."""

    started = time.perf_counter()
    archive = Path(analysis_zarr).expanduser().resolve()
    root_metadata = _metadata(archive)
    if root_metadata is None:
        raise FileNotFoundError(f"Analysis Zarr root metadata not found: {archive}")
    root_attributes = root_metadata.get("attributes")
    root_attributes = root_attributes if isinstance(root_attributes, Mapping) else {}
    del root_metadata
    authority = root_attributes.get(SUBJECT_MASK_BUNDLE_AUTHORITY_ATTR)
    authority = authority if isinstance(authority, Mapping) else None
    active_id = str(authority.get("bundle_id")) if authority else None
    active_digest = authority.get("bundle_manifest_digest") if authority else None
    downstream = _downstream_runs(archive)
    bundles: list[dict[str, object]] = []
    family = archive / SUBJECT_MASK_BUNDLE_FAMILY
    for bundle_id, attributes in _child_groups(family):
        manifest = attributes.get(SUBJECT_MASK_BUNDLE_MANIFEST_ATTRIBUTE)
        manifest = manifest if isinstance(manifest, Mapping) else None
        payload = manifest.get("payload") if manifest is not None else None
        payload = payload if isinstance(payload, Mapping) else {}
        errors = (
            list(validate_subject_mask_bundle_manifest(manifest))
            if manifest is not None
            else ["bundle run_manifest is absent"]
        )
        members = _member_records(archive, payload)
        raw = next((item for item in members if item["role"] == "raw"), None)
        refined = next((item for item in members if item["role"] == "refined"), None)
        summary = payload.get("derivation_summary")
        if isinstance(summary, Mapping):
            derivation: object = _derivation_from_summary(summary)
        elif read_sidecar and refined is not None and refined["run_path"]:
            derivation = _derivation_from_sidecar(archive, str(refined["run_path"]))
        else:
            derivation = NOT_RECORDED_PRE_V6
        manifest_digest = manifest.get("payload_digest") if manifest else None
        active = bool(
            active_id == bundle_id
            and manifest_digest is not None
            and manifest_digest == active_digest
        )
        readiness = attributes.get(SUBJECT_MASK_BUNDLE_SELECTOR_ELIGIBLE_ATTR)
        bundles.append(
            {
                "bundle_id": bundle_id,
                "manifest_schema_version": (
                    manifest.get("schema_version") if manifest else None
                ),
                "manifest_payload_digest": manifest_digest,
                "manifest_valid": not errors,
                "manifest_errors": errors,
                "status": attributes.get("status"),
                "completion_status": attributes.get(RUN_COMPLETION_STATUS_ATTR),
                "completed_at_utc": attributes.get(RUN_COMPLETED_AT_ATTR),
                "recording_identity": payload.get("recording_identity"),
                "active": active,
                "activation_note": (
                    "active (root authority)"
                    if active
                    else (
                        "inactive; readiness flag set (previously activated)"
                        if readiness is True
                        else "inactive; never activated"
                    )
                ),
                "readiness_flag_sticky": readiness,
                "prediction_set": (
                    raw["logical_content_digest"] if raw is not None else None
                ),
                "members": members,
                "derivation": derivation,
                "downstream": downstream.get(bundle_id, []),
            }
        )
    groups: dict[str, list[dict[str, object]]] = {}
    for bundle in bundles:
        key = str(bundle["prediction_set"] or "unknown (no raw member)")
        groups.setdefault(key, []).append(bundle)
    prediction_sets = []
    for key in sorted(
        groups,
        key=lambda value: min(
            str(item["completed_at_utc"] or "") for item in groups[value]
        ),
    ):
        items = sorted(
            groups[key],
            key=lambda item: (str(item["completed_at_utc"] or ""), item["bundle_id"]),
        )
        raw_runs = sorted(
            {
                str(member["run_id"])
                for item in items
                for member in item["members"]  # type: ignore[union-attr]
                if member["role"] == "raw"
            }
        )
        prediction_sets.append(
            {
                "raw_logical_content_digest": key,
                "raw_run_ids": raw_runs,
                "bundles": items,
            }
        )
    known = {str(bundle["bundle_id"]) for bundle in bundles}
    return {
        "schema_id": LISTING_SCHEMA_ID,
        "schema_version": LISTING_SCHEMA_VERSION,
        "metadata_read_policy": METADATA_READ_POLICY,
        "derivation_sidecar_read": bool(read_sidecar),
        "analysis_zarr": str(archive),
        "recording_identity": root_attributes.get("recording_id"),
        "root_authority": (
            {
                "bundle_id": active_id,
                "bundle_manifest_digest": active_digest,
                "generation": root_attributes.get(
                    SUBJECT_MASK_BUNDLE_AUTHORITY_GENERATION_ATTR
                ),
            }
            if authority
            else None
        ),
        "bundle_count": len(bundles),
        "prediction_sets": prediction_sets,
        "downstream_naming_unknown_bundles": {
            bundle_id: runs
            for bundle_id, runs in sorted(downstream.items())
            if bundle_id not in known
        },
        "eye_geometry": (
            "no separate eye-geometry run family; eye geometry is read from "
            "subject-shape runs"
        ),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def _short(value: object, length: int = 12) -> str:
    text = str(value) if value is not None else "-"
    return text[:length] if len(text) > length else text


def _format_derivation(derivation: object) -> list[str]:
    if not isinstance(derivation, Mapping):
        return [f"derivation: {derivation}"]
    if "error" in derivation:
        return [f"derivation ({derivation['source']}): unreadable: {derivation['error']}"]
    lines = [
        f"derivation ({derivation['source']}): finalization method "
        f"{derivation.get('finalization_method')}"
    ]
    eyes = derivation.get("eye_assignment")
    if isinstance(eyes, Mapping):
        for component in sorted(eyes):
            value = eyes[component]
            method = value.get("assignment_method") if isinstance(value, Mapping) else None
            parameters = (
                value.get("assignment_parameters_digest")
                if isinstance(value, Mapping)
                else None
            )
            lines.append(
                f"  {component}: assignment method {method or 'none recorded'}"
                + (f", parameters {_short(parameters)}" if parameters else "")
            )
    return lines


def format_listing(listing: Mapping[str, Any]) -> str:
    lines = [
        f"Analysis store: {listing['analysis_zarr']}",
        f"Recording: {listing['recording_identity']}",
    ]
    authority = listing.get("root_authority")
    if authority:
        lines.append(
            f"Root authority: {authority['bundle_id']} (generation "
            f"{authority['generation']}, manifest {_short(authority['bundle_manifest_digest'])})"
        )
    else:
        lines.append(
            f"Root authority: none ({listing['bundle_count']} bundle(s), none active)"
        )
    for index, group in enumerate(listing["prediction_sets"], start=1):
        lines.append("")
        lines.append(
            f"Prediction set {index}: raw logical content "
            f"{_short(group['raw_logical_content_digest'], 16)} "
            f"(raw runs: {', '.join(group['raw_run_ids'])})"
        )
        for bundle in group["bundles"]:
            marker = "ACTIVE" if bundle["active"] else "inactive"
            lines.append(f"  bundle {bundle['bundle_id']} [{marker}]")
            lines.append(
                f"    manifest v{bundle['manifest_schema_version']}"
                f"{'' if bundle['manifest_valid'] else ' (INVALID)'}, status "
                f"{bundle['status']}/{bundle['completion_status']}, completed "
                f"{bundle['completed_at_utc']}"
            )
            lines.append(f"    {bundle['activation_note']}")
            for member in bundle["members"]:
                acquisition = str(member["acquisition"])
                if not member["acquisition_recorded"]:
                    acquisition += " (pre-v6)"
                state = "" if member["persisted_manifest_matches"] else " [MISMATCH]"
                lines.append(
                    f"    {member['role']:<18} {member['run_id']}  {acquisition}"
                    f"  manifest {_short(member['manifest_payload_digest'])}{state}"
                )
            lines.extend(f"    {line}" for line in _format_derivation(bundle["derivation"]))
            if bundle["downstream"]:
                lines.append("    sealed downstream:")
                for run in bundle["downstream"]:
                    selectors = (
                        f", selected by {','.join(run['family_selectors'])}"
                        if run["family_selectors"]
                        else ""
                    )
                    lines.append(
                        f"      {run['family']}/{run['run_id']} "
                        f"({run['completion_status']}{selectors}; {run['binding']})"
                    )
            else:
                lines.append("    sealed downstream: none")
    unknown = listing.get("downstream_naming_unknown_bundles") or {}
    if unknown:
        lines.append("")
        lines.append("Downstream runs naming a bundle not in this store:")
        for bundle_id, runs in unknown.items():
            for run in runs:
                lines.append(f"  {bundle_id}: {run['family']}/{run['run_id']}")
    lines.append("")
    lines.append(f"Eye geometry: {listing['eye_geometry']}.")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("analysis_zarr", type=Path)
    parser.add_argument("--json", action="store_true", help="Emit the JSON document.")
    parser.add_argument(
        "--read-sidecar",
        action="store_true",
        help=(
            "For bundles before v6, read the refined member's JSON "
            "source-validation sidecar to show its derivation (no array reads)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    listing = list_subject_mask_bundles(
        args.analysis_zarr, read_sidecar=bool(args.read_sidecar)
    )
    if args.json:
        json.dump(listing, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print(format_listing(listing))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "LISTING_SCHEMA_ID",
    "LISTING_SCHEMA_VERSION",
    "METADATA_READ_POLICY",
    "NOT_RECORDED_PRE_V6",
    "format_listing",
    "list_subject_mask_bundles",
    "main",
]
