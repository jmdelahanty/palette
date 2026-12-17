"""Serially publish derived-analysis completion receipts to the registry.

Parallel analysis workers own Zarr publication only.  This finalizer consumes
their immutable completion receipts, freshly revalidates the selected Zarr
runs, and performs the short SQLite transactions serially in one LSF job.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from fisheye.registry.db import Registry, extract_dataset_metadata
from fisheye.registry.stage_catalog import dependency_map
from fisheye.registry.write_policy import REGISTRY_WRITES_DISABLED_ENV
from fisheye.shared.batch_logging import utc_now
from fisheye.registry.derived_analysis_status import (
    emit_derived_analysis_stage_completion,
    emit_eye_angle_stage_completion,
    emit_track_kinematics_stage_completion,
)
from fisheye.shared.json_safety import write_json_atomic
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr.metadata_equivalence import (
    MetadataEquivalenceReceipt,
    validate_direct_consolidated_subtree,
)
from fisheye.shared.zarr_run_completion import resolve_authoritative_run_name

from .storage_contract_catalog import (
    DERIVED_ANALYSIS_STORAGE_CONTRACT_BY_STAGE,
    SERIALIZED_REGISTRY_STAGE_IDS,
)
from .execution_profiles import PRODUCTION_EXECUTION_PROFILE_ID

REPORT_SCHEMA = "palette.derived_analysis_registry_finalizer.v2"
TARGET_RECEIPT_SCHEMA = "palette.chaser_analytics_target_receipt.v1"
REGISTRY_FINALIZATION_EVIDENCE_SCHEMA = (
    "palette.derived_analysis_registry_finalization_evidence.v1"
)
_SUPPORTED_STAGES = SERIALIZED_REGISTRY_STAGE_IDS
_STAGE_DEPENDENCIES = dependency_map()
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FINALIZATION_DETAILS_KEY = "serialized_registry_finalization"


@dataclass(frozen=True)
class RequestedPublication:
    zarr_path: Path
    stage_id: str
    requested_run: str
    receipt_path: Path
    receipt_sha256: str


@dataclass(frozen=True)
class PreparedPublication:
    request: RequestedPublication
    root: Any
    run_group: Any
    registry_run_name: str
    leaf_run_name: str
    run_type: str | None
    metadata_equivalence: MetadataEquivalenceReceipt


def _read_json_object(path: Path) -> tuple[dict[str, Any], str]:
    payload_bytes = path.read_bytes()
    payload = json.loads(payload_bytes)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Receipt must contain one JSON object: {path}")
    return dict(payload), hashlib.sha256(payload_bytes).hexdigest()


def _validate_request_evidence(request: RequestedPublication) -> None:
    if type(request.stage_id) is not str or request.stage_id not in _SUPPORTED_STAGES:
        raise ValueError(f"Unsupported requested stage: {request.stage_id!r}")
    if type(request.requested_run) is not str or not request.requested_run.strip():
        raise ValueError("requested_run must be one nonempty exact string")
    if type(request.receipt_sha256) is not str or not _SHA256.fullmatch(
        request.receipt_sha256
    ):
        raise ValueError("receipt_sha256 must be one lowercase SHA-256 digest")
    if not request.receipt_path.is_file():
        raise FileNotFoundError(
            f"Registry-finalization receipt does not exist: {request.receipt_path}"
        )
    observed = hashlib.sha256(request.receipt_path.read_bytes()).hexdigest()
    if observed != request.receipt_sha256:
        raise RuntimeError(
            "Registry-finalization receipt digest differs from its request: "
            f"path={request.receipt_path}, expected={request.receipt_sha256}, "
            f"observed={observed}"
        )


def _require_text(value: object, *, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field} is required")
    return text


def _execution_report_requests(path: Path) -> list[RequestedPublication]:
    payload, digest = _read_json_object(path)
    if payload.get("schema_id") != "palette.analysis_workflow_execution":
        raise ValueError(f"Unsupported analysis execution receipt: {path}")
    schema_version = payload.get("schema_version")
    if schema_version not in {1, 2, 3, 4}:
        raise ValueError(f"Unsupported analysis execution receipt version: {path}")
    if schema_version == 4 and (
        payload.get("execution_profile_id") != PRODUCTION_EXECUTION_PROFILE_ID
    ):
        raise RuntimeError(
            "Selector-ineligible analysis execution receipts cannot be registry-finalized: "
            f"{path}"
        )
    if payload.get("mode") != "apply" or payload.get("status") != "complete":
        raise RuntimeError(f"Analysis execution receipt is not complete: {path}")
    if payload.get("registry_write_mode") != "deferred_to_serial_finalizer":
        raise RuntimeError(
            f"Analysis execution receipt did not defer registry writes: {path}"
        )
    zarr_path = Path(_require_text(payload.get("zarr_path"), field="zarr_path"))

    execution_plan = payload.get("execution_plan")
    if not isinstance(execution_plan, Mapping):
        raise ValueError(f"Execution receipt lacks execution_plan: {path}")
    commands = execution_plan.get("commands")
    results = payload.get("node_results")
    if not isinstance(commands, list) or not isinstance(results, list):
        raise ValueError(f"Execution receipt lacks commands or node_results: {path}")
    result_rows = [
        item for item in results if isinstance(item, Mapping) and item.get("node_id")
    ]
    result_by_node = {str(item.get("node_id")): item for item in result_rows}
    if len(result_by_node) != len(result_rows):
        raise ValueError(f"Execution receipt repeats a node result: {path}")

    requests: list[RequestedPublication] = []
    for command in commands:
        if not isinstance(command, Mapping):
            raise ValueError(f"Execution command is not an object: {path}")
        node_id = _require_text(command.get("node_id"), field="node_id")
        run_name = _require_text(command.get("output_run"), field="output_run")
        result = result_by_node.get(node_id)
        if not isinstance(result, Mapping) or result.get("status") != "complete":
            raise RuntimeError(
                f"Execution node {node_id!r} is not complete in receipt {path}"
            )
        if str(result.get("run_name") or "") != run_name:
            raise RuntimeError(
                f"Execution node {node_id!r} run identity differs from its command"
            )
        if schema_version in {3, 4}:
            admission = command.get("admission")
            result_admission = result.get("admission")
            if admission is None:
                if result_admission is not None:
                    raise ValueError(
                        f"Execution node {node_id!r} records undeclared admission evidence"
                    )
            else:
                if not isinstance(admission, Mapping) or set(admission) != {
                    "argv",
                    "receipt_path",
                }:
                    raise ValueError(
                        f"Execution node {node_id!r} admission command is malformed"
                    )
                admission_argv = admission.get("argv")
                if not isinstance(admission_argv, list) or not admission_argv:
                    raise ValueError(
                        f"Execution node {node_id!r} admission argv is absent"
                    )
                receipt_path = Path(
                    _require_text(
                        admission.get("receipt_path"),
                        field="admission.receipt_path",
                    )
                )
                if (
                    not receipt_path.is_absolute()
                    or receipt_path != receipt_path.resolve()
                    or not isinstance(result_admission, Mapping)
                    or result_admission.get("status") != "complete"
                    or result_admission.get("receipt_path") != str(receipt_path)
                ):
                    raise RuntimeError(
                        f"Execution node {node_id!r} admission evidence is incomplete"
                    )
                receipt_sha256 = result_admission.get("receipt_sha256")
                if (
                    type(receipt_sha256) is not str
                    or not _SHA256.fullmatch(receipt_sha256)
                    or not receipt_path.is_file()
                    or hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                    != receipt_sha256
                ):
                    raise RuntimeError(
                        f"Execution node {node_id!r} admission receipt digest differs"
                    )
        if schema_version in {2, 3, 4}:
            output_kind = command.get("output_kind")
            if output_kind == "parquet_export":
                if (
                    command.get("node_kind") != "export"
                    or command.get("stage_id") is not None
                ):
                    raise ValueError(
                        f"Execution export command has an invalid stage boundary: {path}"
                    )
                _require_text(command.get("output_root"), field="output_root")
                # Cross-recording query products are validated by the workflow
                # runner but are not scientific Zarr stages and must never be
                # projected into the derived-stage registry.
                continue
            if output_kind != "zarr_stage":
                raise ValueError(
                    f"Execution command has an invalid output kind: {path}"
                )
            if command.get("node_kind") not in {"analysis", "visualization"}:
                raise ValueError(
                    f"Execution Zarr command has an invalid node boundary: {path}"
                )
            output_root = Path(
                _require_text(command.get("output_root"), field="output_root")
            )
            if output_root.expanduser().resolve() != zarr_path.expanduser().resolve():
                raise ValueError(
                    f"Execution Zarr command output root differs from its receipt: {path}"
                )
        stage_id = _require_text(command.get("stage_id"), field="stage_id")
        if stage_id not in _SUPPORTED_STAGES:
            continue
        requests.append(
            RequestedPublication(
                zarr_path=zarr_path,
                stage_id=stage_id,
                requested_run=(
                    f"offline/{run_name}"
                    if stage_id == "track_kinematics"
                    else run_name
                ),
                receipt_path=path,
                receipt_sha256=digest,
            )
        )
    return requests


def _parse_stage_selector(raw: str) -> tuple[str, str]:
    stage_id, separator, run_name = str(raw).partition("=")
    stage_id = stage_id.strip()
    run_name = run_name.strip()
    if not separator or stage_id not in _SUPPORTED_STAGES or not run_name:
        allowed = ", ".join(sorted(_SUPPORTED_STAGES))
        raise ValueError(
            f"--stage-selector must be STAGE=RUN for one of {allowed}: {raw!r}"
        )
    return stage_id, run_name


def _target_receipt_requests(
    target_list: Path,
    status_dir: Path,
    stage_selectors: Sequence[str],
) -> list[RequestedPublication]:
    targets = [
        Path(line.strip()).expanduser().resolve()
        for line in target_list.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not targets:
        raise ValueError(f"Target list is empty: {target_list}")
    if len(set(targets)) != len(targets):
        raise ValueError(f"Target list contains duplicate Zarr paths: {target_list}")
    selectors = [_parse_stage_selector(raw) for raw in stage_selectors]
    if not selectors:
        raise ValueError("At least one --stage-selector is required")

    receipts_by_target: dict[Path, tuple[Path, str, dict[str, Any]]] = {}
    for receipt_path in sorted(status_dir.glob("*.json")):
        payload, digest = _read_json_object(receipt_path)
        if payload.get("schema_id") != TARGET_RECEIPT_SCHEMA:
            continue
        if (
            payload.get("schema_version") not in {1, 2}
            or payload.get("status") != "complete"
        ):
            raise RuntimeError(f"Target receipt is not complete: {receipt_path}")
        if payload.get("registry_write_mode") != "deferred_to_serial_finalizer":
            raise RuntimeError(
                f"Target receipt did not defer registry writes: {receipt_path}"
            )
        zarr_path = (
            Path(_require_text(payload.get("zarr_path"), field="zarr_path"))
            .expanduser()
            .resolve()
        )
        if zarr_path in receipts_by_target:
            raise RuntimeError(f"Duplicate target receipt for {zarr_path}")
        receipts_by_target[zarr_path] = (receipt_path, digest, payload)

    expected = set(targets)
    actual = set(receipts_by_target)
    if expected != actual:
        missing = sorted(str(path) for path in expected - actual)
        unexpected = sorted(str(path) for path in actual - expected)
        raise RuntimeError(
            "Target completion receipts do not exactly match the manifest: "
            f"missing={missing}, unexpected={unexpected}"
        )

    requests: list[RequestedPublication] = []
    for zarr_path in targets:
        receipt_path, digest, payload = receipts_by_target[zarr_path]
        requested_publications = payload.get("requested_publications")
        if not isinstance(requested_publications, Mapping):
            raise ValueError(
                f"Target receipt lacks requested_publications: {receipt_path}"
            )
        for stage_id, run_name in selectors:
            stage_receipt = requested_publications.get(stage_id)
            if (
                not isinstance(stage_receipt, Mapping)
                or stage_receipt.get("requested") is not True
            ):
                raise RuntimeError(
                    f"Target receipt did not request {stage_id}: {receipt_path}"
                )
            receipt_run_name = str(
                stage_receipt.get("run_name")
                or stage_receipt.get("output_run_name")
                or ""
            ).strip()
            if not receipt_run_name:
                raise RuntimeError(
                    f"Target receipt does not bind an exact {stage_id} output run: "
                    f"{receipt_path}"
                )
            requested_run = receipt_run_name if run_name == "latest" else run_name
            if requested_run != receipt_run_name:
                raise RuntimeError(
                    f"{stage_id} selector differs from the target receipt: "
                    f"selector={run_name!r}, receipt={receipt_run_name!r}"
                )
            requests.append(
                RequestedPublication(
                    zarr_path=zarr_path,
                    stage_id=stage_id,
                    requested_run=requested_run,
                    receipt_path=receipt_path,
                    receipt_sha256=digest,
                )
            )
    return requests


def _prepared_publication(
    *,
    request: RequestedPublication,
    root: Any,
    run_group: Any,
    registry_run_name: str,
    leaf_run_name: str,
    run_type: str | None,
) -> PreparedPublication:
    run_path = str(getattr(run_group, "path", "")).strip("/")
    if not run_path:
        raise RuntimeError("Prepared publication run has no canonical Zarr path")
    receipt = validate_direct_consolidated_subtree(
        request.zarr_path,
        subtree_path=run_path,
    )
    return PreparedPublication(
        request=request,
        root=root,
        run_group=run_group,
        registry_run_name=registry_run_name,
        leaf_run_name=leaf_run_name,
        run_type=run_type,
        metadata_equivalence=receipt,
    )


def _prepare(request: RequestedPublication) -> PreparedPublication:
    root = open_zarr_group_direct(request.zarr_path, mode="r")
    if request.stage_id == "eye_angles":
        parent = root.get("analysis/eye_angle_runs")
        if parent is None:
            raise RuntimeError(f"Missing eye-angle parent in {request.zarr_path}")
        selected = resolve_authoritative_run_name(parent)
        requested = (
            selected if request.requested_run == "latest" else request.requested_run
        )
        if not selected or requested != selected:
            raise RuntimeError(
                "Eye-angle receipt does not name the selected canonical run: "
                f"requested={requested!r}, selected={selected!r}, "
                f"zarr={request.zarr_path}"
            )
        if requested not in parent:
            raise RuntimeError(f"Missing selected eye-angle run {requested!r}")
        return _prepared_publication(
            request=request,
            root=root,
            run_group=parent[requested],
            registry_run_name=requested,
            leaf_run_name=requested,
            run_type=None,
        )

    if request.stage_id == "track_kinematics":
        parent = root.get("analysis/track_kinematics_runs")
        if parent is None:
            raise RuntimeError(
                f"Missing track-kinematics parent in {request.zarr_path}"
            )
        selected = resolve_authoritative_run_name(parent)
        requested = (
            selected if request.requested_run == "latest" else request.requested_run
        )
        if not selected or requested != selected:
            raise RuntimeError(
                "Track-kinematics receipt does not name the selected canonical run: "
                f"requested={requested!r}, selected={selected!r}, "
                f"zarr={request.zarr_path}"
            )
        run_type, separator, leaf_name = requested.partition("/")
        if not separator or run_type not in {"online", "offline"} or not leaf_name:
            raise RuntimeError(f"Invalid selected track run identity: {requested!r}")
        if (
            "/" in leaf_name
            or run_type not in parent
            or leaf_name not in parent[run_type]
        ):
            raise RuntimeError(f"Missing selected track run {requested!r}")
        return _prepared_publication(
            request=request,
            root=root,
            run_group=parent[run_type][leaf_name],
            registry_run_name=requested,
            leaf_run_name=leaf_name,
            run_type=run_type,
        )

    contract = DERIVED_ANALYSIS_STORAGE_CONTRACT_BY_STAGE.get(request.stage_id)
    if contract is None:
        raise RuntimeError(f"Unsupported derived-analysis stage: {request.stage_id}")
    parent = root.get(contract.run_parent)
    if parent is None:
        raise RuntimeError(
            f"Missing {request.stage_id} parent {contract.run_parent!r} "
            f"in {request.zarr_path}"
        )
    selected = resolve_authoritative_run_name(parent)
    requested = selected if request.requested_run == "latest" else request.requested_run
    if not selected or requested != selected:
        raise RuntimeError(
            f"{request.stage_id} receipt does not name the selected canonical run: "
            f"requested={requested!r}, selected={selected!r}, "
            f"zarr={request.zarr_path}"
        )
    if not requested or "/" in requested or requested in {".", ".."}:
        raise RuntimeError(
            f"Invalid selected {request.stage_id} run identity: {requested!r}"
        )
    if requested not in parent:
        raise RuntimeError(f"Missing selected {request.stage_id} run {requested!r}")
    return _prepared_publication(
        request=request,
        root=root,
        run_group=parent[requested],
        registry_run_name=requested,
        leaf_run_name=requested,
        run_type=None,
    )


def _deduplicate(
    requests: Sequence[RequestedPublication],
) -> list[RequestedPublication]:
    by_key: dict[tuple[Path, str], RequestedPublication] = {}
    for request in requests:
        _validate_request_evidence(request)
        key = (request.zarr_path.expanduser().resolve(), request.stage_id)
        prior = by_key.get(key)
        if prior is not None:
            if prior.requested_run != request.requested_run:
                raise RuntimeError(
                    f"Conflicting receipts for {key}: "
                    f"{prior.requested_run!r} versus {request.requested_run!r}"
                )
            if (
                prior.receipt_sha256 != request.receipt_sha256
                or prior.receipt_path.resolve() != request.receipt_path.resolve()
            ):
                raise RuntimeError(
                    f"Conflicting receipt evidence for {key} and run "
                    f"{request.requested_run!r}"
                )
        by_key[key] = request
    ordered: list[RequestedPublication] = []
    paths = sorted({key[0] for key in by_key}, key=str)
    for path in paths:
        remaining = {
            stage_id: by_key[(path, stage_id)]
            for candidate_path, stage_id in by_key
            if candidate_path == path
        }
        while remaining:
            ready = sorted(
                stage_id
                for stage_id in remaining
                if not (set(_STAGE_DEPENDENCIES.get(stage_id, ())) & set(remaining))
            )
            if not ready:
                raise RuntimeError(
                    "Derived-analysis registry finalization requests contain a "
                    f"dependency cycle for {path}: {sorted(remaining)}"
                )
            for stage_id in ready:
                ordered.append(remaining.pop(stage_id))
    return ordered


def _registry_finalization_evidence(
    item: PreparedPublication,
) -> dict[str, object]:
    metadata = item.metadata_equivalence
    return {
        "schema_id": REGISTRY_FINALIZATION_EVIDENCE_SCHEMA,
        "schema_version": 1,
        "stage_id": item.request.stage_id,
        "run_name": item.registry_run_name,
        "receipt_sha256": item.request.receipt_sha256,
        "metadata_declarations_sha256": metadata.declarations_sha256,
    }


def _effective_dataset_id(registry: Registry, item: PreparedPublication) -> str:
    metadata = extract_dataset_metadata(
        item.root,
        item.request.zarr_path,
    )
    resolver = getattr(registry, "resolve_effective_dataset_id", None)
    if callable(resolver):
        return str(
            resolver(
                metadata.dataset_id,
                session_uuid=metadata.session_uuid,
                zarr_path=item.request.zarr_path,
            )
        )
    return metadata.dataset_id


def _registry_projection_state(
    registry: Registry,
    item: PreparedPublication,
    *,
    evidence: Mapping[str, object],
) -> str:
    dataset_id = _effective_dataset_id(registry, item)
    row = registry.conn.execute(
        """
        SELECT status, run_name, details_json
        FROM recording_step_status
        WHERE dataset_id = ? AND step_name = ?
        LIMIT 1;
        """,
        (dataset_id, item.request.stage_id),
    ).fetchone()
    if row is None:
        return "missing"
    if row["status"] != "ok" or row["run_name"] != item.registry_run_name:
        return "stale"
    details_raw = row["details_json"]
    try:
        details = json.loads(details_raw) if isinstance(details_raw, str) else {}
    except json.JSONDecodeError:
        details = {}
    if not isinstance(details, Mapping):
        details = {}
    prior = details.get(_FINALIZATION_DETAILS_KEY)
    if prior is None:
        return "unbound"
    if not isinstance(prior, Mapping) or dict(prior) != dict(evidence):
        raise RuntimeError(
            "Registry already binds the selected run to different finalization "
            f"evidence: stage={item.request.stage_id!r}, "
            f"run={item.registry_run_name!r}"
        )
    return "current"


def finalize_registry(
    requests: Sequence[RequestedPublication],
    *,
    registry_path: Path,
    apply: bool,
) -> dict[str, Any]:
    prepared = [_prepare(request) for request in _deduplicate(requests)]
    results: list[dict[str, Any]] = []
    registry: Registry | None = None
    previous_disable = os.environ.pop(REGISTRY_WRITES_DISABLED_ENV, None)
    try:
        if apply:
            if not registry_path.is_file():
                raise FileNotFoundError(f"Registry does not exist: {registry_path}")
            registry = Registry(registry_path)
        for item in prepared:
            wrote = False
            evidence = _registry_finalization_evidence(item)
            projection_state = "not_checked"
            if apply:
                assert registry is not None
                projection_state = _registry_projection_state(
                    registry,
                    item,
                    evidence=evidence,
                )
                if projection_state == "current":
                    wrote = False
                elif item.request.stage_id == "eye_angles":
                    wrote = emit_eye_angle_stage_completion(
                        item.root,
                        item.request.zarr_path,
                        run_group=item.run_group,
                        run_name=item.leaf_run_name,
                        source="serial_derived_analysis_registry_finalizer",
                        registry=registry,
                        invalidate_on_ok=True,
                        registry_publication_details={
                            _FINALIZATION_DETAILS_KEY: evidence
                        },
                    )
                elif item.request.stage_id == "track_kinematics":
                    assert item.run_type is not None
                    wrote = emit_track_kinematics_stage_completion(
                        item.root,
                        item.request.zarr_path,
                        run_group=item.run_group,
                        run_name=item.leaf_run_name,
                        run_type=item.run_type,
                        source="serial_derived_analysis_registry_finalizer",
                        registry=registry,
                        invalidate_on_ok=True,
                        registry_publication_details={
                            _FINALIZATION_DETAILS_KEY: evidence
                        },
                    )
                else:
                    wrote = emit_derived_analysis_stage_completion(
                        item.root,
                        item.request.zarr_path,
                        stage_id=item.request.stage_id,
                        run_group=item.run_group,
                        run_name=item.leaf_run_name,
                        source="serial_derived_analysis_registry_finalizer",
                        registry=registry,
                        invalidate_on_ok=True,
                        details={_FINALIZATION_DETAILS_KEY: evidence},
                    )
                if projection_state != "current" and not wrote:
                    raise RuntimeError(
                        f"Registry publication returned false for "
                        f"{item.request.stage_id} {item.registry_run_name}"
                    )
                if (
                    _registry_projection_state(
                        registry,
                        item,
                        evidence=evidence,
                    )
                    != "current"
                ):
                    raise RuntimeError(
                        "Registry publication did not persist its exact finalization "
                        f"evidence for {item.request.stage_id} "
                        f"{item.registry_run_name}"
                    )
            results.append(
                {
                    "zarr_path": str(item.request.zarr_path),
                    "stage_id": item.request.stage_id,
                    "run_name": item.registry_run_name,
                    "receipt_path": str(item.request.receipt_path),
                    "receipt_sha256": item.request.receipt_sha256,
                    "metadata_equivalence": item.metadata_equivalence.to_json(),
                    "registry_finalization_evidence": evidence,
                    "status": (
                        "published"
                        if wrote
                        else (
                            "already_published"
                            if apply and projection_state == "current"
                            else "validated"
                        )
                    ),
                }
            )
        integrity = "not_checked"
        if registry is not None:
            integrity = str(
                registry.conn.execute("PRAGMA integrity_check;").fetchone()[0]
            )
            if integrity != "ok":
                raise RuntimeError(f"Registry integrity_check failed: {integrity}")
    finally:
        if registry is not None:
            registry.close()
        if previous_disable is not None:
            os.environ[REGISTRY_WRITES_DISABLED_ENV] = previous_disable

    return {
        "schema_id": REPORT_SCHEMA,
        "schema_version": 2,
        "status": "complete",
        "mode": "apply" if apply else "dry_run",
        "completed_at_utc": utc_now(),
        "registry": str(registry_path),
        "registry_integrity": integrity,
        "publication_count": len(results),
        "publications": results,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--execution-report", action="append", type=Path)
    source.add_argument("--target-list", type=Path)
    parser.add_argument("--status-dir", type=Path)
    parser.add_argument("--stage-selector", action="append", default=[])
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output-json", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.execution_report:
        if args.status_dir is not None or args.stage_selector:
            raise ValueError(
                "--status-dir/--stage-selector are only valid with --target-list"
            )
        requests = [
            request
            for path in args.execution_report
            for request in _execution_report_requests(path.expanduser().resolve())
        ]
    else:
        if args.status_dir is None:
            raise ValueError("--target-list requires --status-dir")
        requests = _target_receipt_requests(
            args.target_list.expanduser().resolve(),
            args.status_dir.expanduser().resolve(),
            args.stage_selector,
        )
    report = finalize_registry(
        requests,
        registry_path=args.registry.expanduser().resolve(),
        apply=bool(args.apply),
    )
    if args.output_json is not None:
        output_path = args.output_json.expanduser().resolve()
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite finalizer report: {output_path}"
            )
        write_json_atomic(output_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "REPORT_SCHEMA",
    "TARGET_RECEIPT_SCHEMA",
    "RequestedPublication",
    "finalize_registry",
    "main",
]
