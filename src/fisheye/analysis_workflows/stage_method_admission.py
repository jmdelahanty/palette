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
)
from .contracts import AnalysisWorkflow

EYE_MASK_QUALITY_GATE_UNAVAILABLE = (
    "the profile requires the eye-mask quality gate "
    "(stage_methods.eye_angles.mask_quality_gate), but this Palette version has "
    "no maintained way to bind an eye-mask quality run to eye angles; refusing "
    "to compute them ungated"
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
        eye_writer._require_v6_eye_assignment_evidence(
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


def _admit_eye_angles(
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
    if method.get("mask_quality_gate") is not None:
        refusals.append(EYE_MASK_QUALITY_GATE_UNAVAILABLE)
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
            zarr_path, status, method=method, statuses=statuses
        )
    if status.stage_id == "eye_geometry":
        return _admit_eye_geometry(zarr_path, status, method=method)
    raise ValueError(f"stage {status.stage_id!r} declares a method nothing admits")


__all__ = ["EYE_MASK_QUALITY_GATE_UNAVAILABLE", "admit_declared_stage_method"]
