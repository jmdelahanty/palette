"""Publish a canonical detect run from the rig's live acquisition crop ledger.

Plan-first.  The default mode opens the analysis Zarr read-only, resolves and
cross-checks the sealed sources (camera-frame record, the pointer-selected
crop ledger by its ``record_sha256``, and the realtime-products record by its
``record_sha256``), binds the ledger to canonical-detection v1 arrays in
memory, and writes only ``--result-json``.

``--apply`` builds the candidate under ``--scratch-root`` (node-local) and
publishes it into ``detect_runs/<run>`` through the shared native canonical
publisher (atomic run publisher, archive metadata lock, reconsolidation and
post-copy revalidation).  Without ``--activate`` the run is sealed
selector-ineligible and may sit beside an existing active detect run.
``--activate`` seals it selector-eligible and selects it, and is refused when
``detect_runs`` already selects any detection authority (checked in the plan
and again under the publication lock).

The run carries run-manifest v3 with ``source_evidence_kind =
acquisition_live_detection``.  Downstream stages (dish gate, detect quality,
refinement and finalization, crop) consume it unchanged.  This tool never
writes the registry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from fisheye.detection.acquisition_live_binding import (
    AcquisitionLiveDetectionRefusal,
    BoundAcquisitionLiveDetection,
    bind_acquisition_live_detections,
)
from fisheye.detection.acquisition_live_sources import (
    AcquisitionLiveDetectionSources,
    inspect_detect_family,
    load_acquisition_live_detection_sources,
    open_archive_read_only,
)
from fisheye.registry.write_policy import registry_writes_disabled
from fisheye.shared.json_safety import json_attr_safe, write_json_atomic
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr.canonical_detection_manifest import (
    CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION,
    CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE,
    build_acquisition_live_detection_source_evidence,
    canonical_detection_logical_content_digest,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_bytes


RESULT_SCHEMA_ID = "palette.acquisition_live_detection.publication_result"
RESULT_SCHEMA_VERSION = 1
COMMAND = "fisheye.utils.publish_acquisition_live_detect_run"
PROVENANCE_SCHEMA_ID = "palette.acquisition_live_detection.publication_provenance"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _refusal(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _rescan_expectation(run_id: str, *, activate: bool) -> str:
    text = (
        f"A later workstation rescan sees detect_runs/{run_id} as a complete "
        "canonical run whose v3 manifest validates (validate_canonical_detection_"
        "run_manifest accepts the acquisition_live_detection kind)."
    )
    if activate:
        text += (
            " Because it is activated, latest, latest_complete, the canonical-v3 "
            "authority contract and the manifest digest name this run, so the "
            "registry's canonical-detection check binds it as the selected raw "
            "detection."
        )
    else:
        text += (
            " It is selector-ineligible: no selector names it and stage resolution "
            "keeps any existing active detect run."
        )
    return text


def _base_result(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema_id": RESULT_SCHEMA_ID,
        "schema_version": RESULT_SCHEMA_VERSION,
        "mode": "apply" if args.apply else "plan",
        "status": "refused",
        "analysis_zarr": str(Path(args.analysis_zarr).expanduser().resolve()),
        "recording_identity": str(args.recording_identity),
        "run_id": str(args.run_id),
        "group_path": f"detect_runs/{args.run_id}",
        "requested_activation": bool(args.activate),
        "inputs": {
            "ledger_record_sha256": str(args.ledger_record_sha256),
            "realtime_products_record_sha256": str(
                args.realtime_products_record_sha256
            ),
        },
        "source_evidence_kind": CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE,
        "run_manifest_schema_version": (
            CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
        ),
        "metadata_read_mode": None,
        "refusals": [],
        "registry_writes_disabled": registry_writes_disabled(),
        "registry_updated": False,
    }


def _plan(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], AcquisitionLiveDetectionSources | None, BoundAcquisitionLiveDetection | None]:
    result = _base_result(args)
    try:
        sources = load_acquisition_live_detection_sources(
            Path(args.analysis_zarr),
            recording_identity=args.recording_identity,
            ledger_record_sha256=args.ledger_record_sha256,
            realtime_products_record_sha256=args.realtime_products_record_sha256,
        )
        result["metadata_read_mode"] = sources.metadata_read_mode
        bound = bind_acquisition_live_detections(
            sources.ledger,
            recording_identity=sources.recording_identity,
            camera_serial=sources.camera_serial,
            n_frames=sources.n_frames,
            source_width=sources.source_width,
            source_height=sources.source_height,
        )
    except AcquisitionLiveDetectionRefusal as exc:
        result["refusals"].append(_refusal(exc.code, exc.detail))
        return result, None, None

    family = inspect_detect_family(open_archive_read_only(sources.analysis_zarr))
    rows_by_status = sources.realtime_rows_by_status
    result.update(
        {
            "camera_serial": sources.camera_serial,
            "n_frames": sources.n_frames,
            "source_width": sources.source_width,
            "source_height": sources.source_height,
            "source_frame_authority": dict(sources.source_frame_authority),
            "source_pixel_authority": dict(sources.source_pixel_authority),
            "acquisition_crop_ledger": dict(sources.ledger_binding),
            "realtime_products": dict(sources.realtime_binding),
            "model_artifact": {"role": "detect_model", **dict(sources.model_artifact)},
            "detection_rows": bound.dimensions.n_instances,
            "failed_crop_frame_count": bound.failed_crop_frame_count,
            "ledger_selection_policies": list(bound.ledger_selection_policies),
            "binding_digest": bound.binding_evidence["digest"],
            "logical_content_digest": canonical_detection_logical_content_digest(
                dict(bound.arrays), dimensions=bound.dimensions
            ),
            "realtime_rows_by_status": rows_by_status,
            "realtime_detection_status_agrees_with_ledger": (
                None
                if not isinstance(rows_by_status, Mapping)
                or "detections" not in rows_by_status
                else rows_by_status.get("detections") == bound.detected_frame_count
            ),
            "detect_family": family,
            "coordinate_correction_applied": "none",
        }
    )
    if args.run_id in family["runs"]:
        result["refusals"].append(
            _refusal("run_id_exists", f"detect_runs/{args.run_id} already exists")
        )
    if args.activate and family["active"]:
        result["refusals"].append(
            _refusal(
                "active_detection_family",
                "detect_runs already selects a detection authority "
                f"{family['active_attrs']!r}; activation is refused.  Publish "
                "without --activate to place a selector-ineligible run beside it.",
            )
        )
    if args.activate:
        result["publication_mode"] = "activate"
    elif family["active"]:
        result["publication_mode"] = "selector_ineligible_beside_active"
    else:
        result["publication_mode"] = "selector_ineligible"
    result["registry_rescan_expectation"] = _rescan_expectation(
        args.run_id, activate=bool(args.activate)
    )
    if not result["refusals"]:
        result["status"] = "ready"
    return result, sources, bound


def _apply(
    args: argparse.Namespace,
    result: dict[str, Any],
    sources: AcquisitionLiveDetectionSources,
    bound: BoundAcquisitionLiveDetection,
) -> dict[str, Any]:
    from fisheye.analysis_workflows.native_canonical_detection_publication import (
        ActiveDetectionFamilyError,
        publish_native_canonical_detection_candidate,
    )
    from fisheye.detection.native_canonical_candidate import (
        write_canonical_detection_candidate,
    )

    model_artifact = dict(sources.model_artifact)
    provenance = build_writer_run_provenance(
        command=COMMAND,
        params={
            "run_id": args.run_id,
            "activate": bool(args.activate),
            "ledger_record_sha256": args.ledger_record_sha256,
            "realtime_products_record_sha256": args.realtime_products_record_sha256,
        },
        input_run_ids={"acquisition_crop_ledger": sources.ledger.run_name},
        input_artifacts=[{"role": "detect_model", **model_artifact}],
    )
    provenance["provenance_schema_id"] = PROVENANCE_SCHEMA_ID
    provenance["acquisition_live_detection_binding"] = dict(bound.binding_evidence)
    provenance = json.loads(json.dumps(json_attr_safe(provenance), allow_nan=False))
    canonical_json_bytes(provenance)
    evidence = build_acquisition_live_detection_source_evidence(
        dimensions=bound.dimensions,
        recording_identity=sources.recording_identity,
        camera_serial=sources.camera_serial,
        source_frame_authority=sources.source_frame_authority,
        source_pixel_authority=sources.source_pixel_authority,
        acquisition_crop_ledger=sources.ledger_binding,
        realtime_products=sources.realtime_binding,
        model_artifact=model_artifact,
        realtime_products_schema=sources.realtime_products_schema,
        ledger_selection_policies=list(bound.ledger_selection_policies),
        failed_crop_frame_count=bound.failed_crop_frame_count,
        run_provenance=provenance,
    )
    scratch_root = Path(args.scratch_root).expanduser().resolve()
    candidate_path = scratch_root / f"{args.run_id}.candidate.zarr"
    candidate = write_canonical_detection_candidate(
        destination=candidate_path,
        run_id=args.run_id,
        recording_identity=sources.recording_identity,
        dimensions=bound.dimensions,
        arrays=bound.arrays,
        source_evidence=evidence,
        source_evidence_kind=CANONICAL_DETECTION_SOURCE_KIND_ACQUISITION_LIVE,
        receipt_binding={
            "acquisition_live_binding_digest": bound.binding_evidence["digest"]
        },
        publication_selector_eligible=bool(args.activate),
    )
    try:
        publication = publish_native_canonical_detection_candidate(
            analysis_zarr=sources.analysis_zarr,
            candidate_zarr=candidate.output_path,
            run_id=candidate.run_id,
            recording_identity=sources.recording_identity,
            expected_manifest_schema_version=(
                CANONICAL_DETECTION_COORDINATE_RUN_MANIFEST_SCHEMA_VERSION
            ),
            activate=bool(args.activate),
            copy_backend=args.copy_backend,
            require_no_active_detection=bool(args.activate),
        )
    except ActiveDetectionFamilyError as exc:
        result["refusals"].append(_refusal("active_detection_family", str(exc)))
        result["status"] = "refused"
        result["candidate_zarr"] = str(candidate.output_path)
        return result
    result.update(
        {
            "status": "complete",
            "candidate_zarr": str(candidate.output_path),
            "run_manifest_digest": candidate.manifest["payload_digest"],
            "publication": {
                "group_path": publication["group_path"],
                "run_manifest_digest": publication["run_manifest_digest"],
                "selector_eligible": publication["selector_eligible"],
                "selector_activation": publication["selector_activation"],
                "storage_profile_id": publication["storage_profile_id"],
                "registry_updated": publication["registry_updated"],
                "published_at_utc": publication["published_at_utc"],
            },
            "registry_updated": False,
        }
    )
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--analysis-zarr", required=True, type=Path)
    parser.add_argument("--recording-identity", required=True)
    parser.add_argument("--ledger-record-sha256", required=True)
    parser.add_argument("--realtime-products-record-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--scratch-root",
        required=True,
        type=Path,
        help="Node-local directory for the candidate; used only with --apply.",
    )
    parser.add_argument("--result-json", required=True, type=Path)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Publish into detect_runs/<run>.  Default is a read-only plan.",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help=(
            "Seal the run selector-eligible and select it.  Refused while "
            "detect_runs selects any detection authority."
        ),
    )
    parser.add_argument("--copy-backend", choices=("python", "rsync"), default="python")
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not _RUN_ID_RE.fullmatch(str(args.run_id)):
        parser.error("--run-id must be one safe group name.")
    archive = Path(args.analysis_zarr).expanduser().resolve()
    result_json = Path(args.result_json).expanduser().resolve()
    scratch = Path(args.scratch_root).expanduser().resolve()
    for label, path in (("--result-json", result_json), ("--scratch-root", scratch)):
        if path == archive or archive in path.parents:
            parser.error(f"{label} must not be inside the analysis Zarr.")


def run(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any]]:
    parser = _parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    result, sources, bound = _plan(args)
    if args.apply and result["status"] == "ready":
        assert sources is not None and bound is not None
        try:
            result = _apply(args, result, sources, bound)
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
            write_json_atomic(
                Path(args.result_json).expanduser().resolve(), json_attr_safe(result)
            )
            raise
    write_json_atomic(
        Path(args.result_json).expanduser().resolve(), json_attr_safe(result)
    )
    code = 0 if result["status"] in {"ready", "complete"} else 2
    return code, result


def main(argv: Sequence[str] | None = None) -> int:
    code, result = run(argv)
    summary = {
        key: result.get(key)
        for key in (
            "mode",
            "status",
            "run_id",
            "publication_mode",
            "detection_rows",
            "failed_crop_frame_count",
            "refusals",
        )
    }
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), file=sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
