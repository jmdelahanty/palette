"""Planning-time admission of a workflow profile's declared stage methods.

A profile's ``stage_methods`` fixes scientific choices such as the eye-angle
method version.  This module decides, before anything runs, whether a recording
can satisfy them and whether a persisted run may be reused under them.  It
applies the eye-angle writer's own evidence reader and policy rather than a
second copy, and is never called for a profile that declares no methods.

It reads Zarr metadata and, for a published refined-mask run, the JSON
validation receipt its manifest binds.  It opens no array payload.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Mapping

from fisheye.shared.zarr_io import open_zarr_root

from .availability import (
    StageAvailability,
    selected_refined_subject_mask_run,
    subject_mask_quality_manifest_payload,
)
from .contracts import AnalysisWorkflow

EYE_MASK_QUALITY_GATE_UNAVAILABLE = (
    "the profile requires the eye-mask quality gate "
    "(stage_methods.eye_angles.mask_quality_gate), but its eye_angles node does "
    "not depend on a subject_mask_quality stage that would produce the gating "
    "run; refusing to compute them ungated"
)


def _component_assignment_refusal(
    zarr_path: Path,
    masks: StageAvailability | None,
    *,
    method_version: str,
) -> str | None:
    """Say why the selected refined masks cannot feed ``method_version``."""

    if masks is None or not masks.available:
        # The unavailable prerequisite already blocks the eye branch.
        return None
    from fisheye.analysis import eye_angle_analysis as eye_writer
    from fisheye.shared.eye_geometry_source import (
        build_refined_eye_assignment_evidence,
    )

    try:
        refined_run = selected_refined_subject_mask_run(zarr_path, masks.run_name or "")
        if refined_run is None:
            raise ValueError(f"{masks.run_name!r} names no active refined-mask run.")
        eye_writer.require_component_eye_assignment_evidence(
            build_refined_eye_assignment_evidence(
                open_zarr_root(zarr_path, mode="r"), refined_run
            )
        )
    except Exception as exc:
        return (
            f"{method_version} requires refined eye masks assigned by "
            f"{eye_writer.EYE_ANGLE_V6_REQUIRED_EYE_ASSIGNMENT_METHOD}, which the "
            f"selected masks {masks.run_name!r} do not establish: {exc} "
            "Re-finalize this recording's eye masks with the component assignment, "
            "or use a profile whose eye-angle method does not need it"
        )
    return None


def _same_refined_run_refusal(
    zarr_path: Path,
    statuses: Mapping[str, StageAvailability],
    *,
    gated: bool,
) -> str | None:
    """Say why the persisted eye-angle sources do not share one refined run.

    Subject shape, eye geometry and the quality run each seal the refined mask
    run they read.  The eye-angle writer refuses at apply time when they differ;
    this refuses at planning time, from metadata only.  A stage that has no
    persisted run yet is computed from the selected masks and is not compared.
    The anchor is the selected refined run's live ``run_manifest``.
    """

    masks = statuses.get("refined_subject_masks")
    if masks is None or not masks.available:
        return None
    from fisheye.analysis import eye_angle_analysis as eye_writer
    from fisheye.shared.eye_geometry_run_contract import (
        EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR,
    )
    from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

    def persisted(stage_id: str) -> StageAvailability | None:
        status = statuses.get(stage_id)
        if status is None or not status.available or not status.artifact_path:
            return None
        return status

    shape, geometry, quality = (
        persisted("subject_shape"),
        persisted("eye_geometry"),
        persisted("subject_mask_quality"),
    )
    if shape is None and geometry is None and quality is None:
        return None
    try:
        root = open_zarr_root(zarr_path, mode="r")
        refined_run = selected_refined_subject_mask_run(zarr_path, masks.run_name or "")
        if refined_run is None:
            raise ValueError(f"{masks.run_name!r} names no active refined-mask run.")
        refined_path = f"refined_subject_masks_runs/{refined_run}"
        manifest = root[refined_path].attrs.get("run_manifest")
        payload_digest = (
            manifest.get("payload_digest") if isinstance(manifest, Mapping) else None
        )
        if not isinstance(payload_digest, str) or not payload_digest:
            raise ValueError(f"{refined_path} carries no run_manifest payload digest.")
        mismatches: list[str] = []
        if shape is not None:
            binding = eye_writer.subject_shape_refined_binding(
                root[shape.artifact_path]
            )
            if binding is None:
                if gated:
                    mismatches.append(
                        f"subject-shape run {shape.run_name!r} seals no refined run "
                        "(it is not bundle-sourced), which the eye-mask quality "
                        "gate requires"
                    )
            elif (
                str(binding["refined_run_path"]).lstrip("/") != refined_path
                or binding["refined_manifest_payload_digest"] != payload_digest
            ):
                mismatches.append(
                    f"subject-shape run {shape.run_name!r} seals {binding}"
                )
        if geometry is not None:
            identity = root[geometry.artifact_path].attrs.get(
                EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR
            )
            source = (
                identity.get("refined_source") if isinstance(identity, Mapping) else None
            )
            reference = (
                source.get("run_manifest") if isinstance(source, Mapping) else None
            )
            sealed = (
                (
                    str(source.get("run_path")).lstrip("/"),
                    reference.get("payload_digest"),
                )
                if isinstance(source, Mapping) and isinstance(reference, Mapping)
                else (None, None)
            )
            if sealed != (refined_path, payload_digest):
                mismatches.append(
                    f"eye-geometry run {geometry.run_name!r} seals refined run "
                    f"{sealed[0]!r} digest {sealed[1]!r}"
                )
        if quality is not None:
            snapshot = subject_mask_quality_manifest_payload(
                dict(root[quality.artifact_path].attrs)
            ).get("source_refined_subject_mask_snapshot")
            sealed_quality = (
                (snapshot.get("run_name"), snapshot.get("manifest_digest"))
                if isinstance(snapshot, Mapping)
                else (None, None)
            )
            if sealed_quality != (refined_run, canonical_json_sha256(manifest)):
                mismatches.append(
                    f"mask-quality run {quality.run_name!r} seals refined run "
                    f"{sealed_quality[0]!r} manifest {sealed_quality[1]!r}"
                )
    except Exception as exc:
        return (
            "the refined run behind the persisted eye-angle sources cannot be "
            f"established: {exc}"
        )
    if not mismatches:
        return None
    return (
        "the persisted eye-angle sources do not derive from the selected refined "
        f"run {refined_path!r} (run-manifest payload digest {payload_digest}): "
        + "; ".join(mismatches)
    )


def _gate_reuse_mismatch(
    run_attrs: Mapping[str, object], planned: str | None
) -> str | None:
    """Say why an eye-angle run was not gated by the planned quality run."""

    from fisheye.shared.zarr.subject_mask_quality_verdicts import (
        QUALITY_STORE_RECORDING_ARCHIVE,
    )

    contracts = run_attrs.get("eye_angle_source_contracts")
    gate = contracts.get("mask_quality") if isinstance(contracts, Mapping) else None
    record = gate.get("quality_run") if isinstance(gate, Mapping) else None
    if not isinstance(record, Mapping):
        return "is not gated by an eye-mask quality run"
    if record.get("quality_store") != QUALITY_STORE_RECORDING_ARCHIVE:
        return "was gated by a quality run outside this recording"
    if planned is None or record.get("run_name") != planned:
        return (
            f"was gated by mask-quality run {record.get('run_name')!r}, not the "
            f"planned {planned!r}"
        )
    return None


def _admit_eye_angles(
    workflow: AnalysisWorkflow,
    zarr_path: Path,
    status: StageAvailability,
    *,
    method: Mapping[str, str],
    statuses: Mapping[str, StageAvailability],
) -> StageAvailability:
    from fisheye.analysis import eye_angle_analysis as eye_writer

    version = method["method_version"]
    refusals: list[str] = []
    if version in eye_writer.EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
        refusal = _component_assignment_refusal(
            zarr_path,
            statuses.get("refined_subject_masks"),
            method_version=version,
        )
        if refusal is not None:
            refusals.append(refusal)
    gated = method.get("mask_quality_gate") is not None
    if gated and not _eye_angles_depend_on_quality_stage(workflow):
        refusals.append(EYE_MASK_QUALITY_GATE_UNAVAILABLE)
    if version in eye_writer.EYE_ANGLE_SUBJECT_SHAPE_BODY_FRAME_METHOD_VERSIONS:
        refusal = _same_refined_run_refusal(zarr_path, statuses, gated=gated)
        if refusal is not None:
            refusals.append(refusal)
    if refusals:
        refusal = "; ".join(refusals)
        return replace(status, available=False, reason=refusal, refusal=refusal)
    if not status.available or not status.artifact_path:
        return status

    run_attrs = dict(
        open_zarr_root(zarr_path, mode="r")[status.artifact_path].attrs
    )
    observed = run_attrs.get("method_version")
    if observed != version:
        return replace(
            status,
            available=False,
            reason=(
                f"selected run {status.run_name!r} is {observed!r}, but the profile "
                f"declares {version!r}"
            ),
        )
    if version == eye_writer.EYE_ANGLE_METHOD_VERSION_V7:
        geometry = statuses.get("eye_geometry")
        planned = geometry.run_name if geometry is not None else None
        try:
            sealed = eye_writer.v7_ellipse_eye_geometry_run_from_attrs(run_attrs)
        except ValueError as exc:
            return replace(status, available=False, reason=str(exc))
        if sealed != planned:
            return replace(
                status,
                available=False,
                reason=(
                    f"selected run {status.run_name!r} read eye-geometry run "
                    f"{sealed!r}, not the planned {planned!r}"
                ),
            )
    if gated:
        quality = statuses.get("subject_mask_quality")
        mismatch = _gate_reuse_mismatch(
            run_attrs, quality.run_name if quality is not None else None
        )
        if mismatch is not None:
            return replace(
                status,
                available=False,
                reason=f"selected run {status.run_name!r} {mismatch}",
            )
    return status


def _admit_eye_geometry(
    zarr_path: Path,
    status: StageAvailability,
    *,
    method: Mapping[str, str],
) -> StageAvailability:
    if not status.available or not status.artifact_path:
        return status
    from fisheye.shared.eye_geometry_run_contract import (
        EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR,
    )

    identity = open_zarr_root(zarr_path, mode="r")[status.artifact_path].attrs.get(
        EYE_GEOMETRY_SCIENTIFIC_IDENTITY_ATTR
    )
    recipe = identity.get("recipe") if isinstance(identity, Mapping) else None
    observed = recipe.get("recipe_id") if isinstance(recipe, Mapping) else None
    if observed == method["recipe_id"]:
        return status
    return replace(
        status,
        available=False,
        reason=(
            f"selected eye-geometry run {status.run_name!r} records recipe "
            f"{observed!r}, but the profile declares {method['recipe_id']!r}"
        ),
    )


def _eye_angles_depend_on_quality_stage(workflow: AnalysisWorkflow) -> bool:
    nodes = workflow.node_by_id
    return any(
        nodes[dependency].stage_id == "subject_mask_quality"
        for node in workflow.nodes
        if node.stage_id == "eye_angles"
        for dependency in node.depends_on
    )


def _admit_subject_mask_quality(
    zarr_path: Path,
    status: StageAvailability,
    *,
    method: Mapping[str, str],
) -> StageAvailability:
    """Refuse a named quality run that another recipe computed."""

    if not status.available or not status.artifact_path:
        return status
    payload = subject_mask_quality_manifest_payload(
        dict(open_zarr_root(zarr_path, mode="r")[status.artifact_path].attrs)
    )
    schema = payload.get("logical_schema")
    profile = schema.get("profile") if isinstance(schema, Mapping) else None
    observed = (
        (profile.get("profile_id"), str(profile.get("profile_version")))
        if isinstance(profile, Mapping)
        else (None, None)
    )
    declared = (method["recipe_id"], method["recipe_version"])
    if observed == declared:
        return status
    reason = (
        f"named mask-quality run {status.run_name!r} records recipe "
        f"{observed[0]!r} version {observed[1]!r}, but the profile declares "
        f"{declared[0]!r} version {declared[1]!r}"
    )
    return replace(status, available=False, reason=reason, refusal=reason)


def admit_declared_stage_method(
    workflow: AnalysisWorkflow,
    zarr_path: Path,
    status: StageAvailability,
    *,
    statuses: Mapping[str, StageAvailability],
) -> StageAvailability:
    """Apply the profile's declared method to one resolved stage status.

    ``statuses`` holds the already resolved upstream stages.  A stage without a
    declared method is returned unchanged.
    """

    method = workflow.stage_methods.get(status.stage_id)
    if method is None:
        return status
    if status.stage_id == "eye_angles":
        return _admit_eye_angles(
            workflow, zarr_path, status, method=method, statuses=statuses
        )
    if status.stage_id == "eye_geometry":
        return _admit_eye_geometry(zarr_path, status, method=method)
    if status.stage_id == "subject_mask_quality":
        return _admit_subject_mask_quality(zarr_path, status, method=method)
    raise ValueError(f"stage {status.stage_id!r} declares a method nothing admits")


__all__ = ["EYE_MASK_QUALITY_GATE_UNAVAILABLE", "admit_declared_stage_method"]
