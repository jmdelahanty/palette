"""Millimetre margin for registered detection gates.

A margin gate replaces the selected candidate's ``valid_detection_region`` with
the candidate's physical inner rim (centre unchanged) widened by an explicit
margin in millimetres.  The millimetre-to-pixel scale is the rig's own camera
scale for the dish top-rim plane, read from the exact rim observation whose
file bytes the selected acquisition candidate binds by SHA-256.  Nothing here
guesses a scale: a candidate without a physical inner rim (the Palette image
fit) or without a verifiable observation is refused.

The verified scale is persisted inside the gate run.  Consumers rebuild the
margin from that persisted scale plus the selected candidate record and must
obtain exactly the stored geometry; they do not need the recording folder.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from fisheye.analysis_workflows.materializers.arena_geometry_candidates import (
    ACQUISITION_CANDIDATE_KIND,
    CANDIDATE_RUNS_PARENT,
)
from fisheye.shared.json_safety import strict_json_dumps

GATE_MARGIN_SCHEMA_ID = "palette.registered_detection_gate_margin"
GATE_MARGIN_SCHEMA_VERSION = 1
CAMERA_SCALE_SCHEMA_ID = "palette.registered_detection_gate_camera_scale"
CAMERA_SCALE_SCHEMA_VERSION = 1
CAMERA_SCALE_SOURCE = "acquisition_rim_observation.accepted_inner_rim_boundary.camera_scale"
CAMERA_SCALE_DERIVATION = "accepted_camera_radius_px_divided_by_physical_inner_radius_mm"
MARGIN_BASE_CIRCLE = "selected_candidate.physical_inner_rim"
MARGIN_DERIVATION = "physical_inner_rim_radius_plus_margin_mm_times_camera_pixels_per_mm_v1"
_GEOMETRY_ASSETS = Path("raw/recording_geometry_bundle/recording_geometry_assets")
_OBSERVATION_RELATIVE_PATHS = (
    "cameras/Cam{serial}/daily_registration/rim_observation/observation.json",
    "cameras/Cam{serial}/physical_registration/observation.json",
)
_PX_TOLERANCE = 1e-6
_SCALE_RELATIVE_TOLERANCE = 1e-9


def _finite_positive(value: object, *, label: str) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite positive number.") from exc
    if isinstance(value, bool) or not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a finite positive number.")
    return result


def normalize_margin_mm(value: object) -> float:
    """Return one finite, non-negative margin in millimetres."""

    if isinstance(value, bool):
        raise ValueError("gate margin must be a number of millimetres.")
    try:
        margin = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError("gate margin must be a number of millimetres.") from exc
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("gate margin must be finite and non-negative millimetres.")
    return margin


def _circle(container: object, *, label: str) -> tuple[float, float, float]:
    if not isinstance(container, Mapping):
        raise ValueError(f"{label} is missing.")
    geometry = container.get("geometry")
    if not isinstance(geometry, Mapping) or geometry.get("type") != "circle":
        raise ValueError(f"{label} must be one circle.")
    center = geometry.get("center_px")
    if not isinstance(center, Mapping):
        raise ValueError(f"{label} lacks center_px.")
    x = float(center.get("x"))  # type: ignore[arg-type]
    y = float(center.get("y"))  # type: ignore[arg-type]
    radius = _finite_positive(geometry.get("radius_px"), label=f"{label}.radius_px")
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{label} centre is not finite.")
    return x, y, radius


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=_PX_TOLERANCE)


def selected_acquisition_candidate_record(
    root: Any, selected_candidate: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Load the exact acquisition candidate record the selection binds."""

    if selected_candidate.get("candidate_kind") != ACQUISITION_CANDIDATE_KIND:
        raise ValueError(
            "A millimetre gate margin requires a selected acquisition candidate: "
            "only it carries the physical inner rim and the rig camera scale. "
            f"Selected kind is {selected_candidate.get('candidate_kind')!r}."
        )
    run_name = str(selected_candidate.get("run_name") or "").strip()
    if not run_name or "/" in run_name:
        raise ValueError("Selected candidate run name is invalid.")
    try:
        group = root[f"analysis/{CANDIDATE_RUNS_PARENT}/{run_name}"]
    except KeyError as exc:
        raise ValueError(f"Selected candidate run is missing: {run_name}") from exc
    record = group.attrs.get("candidate_record")
    if not isinstance(record, Mapping):
        raise ValueError("Selected candidate run lacks candidate_record.")
    digest = hashlib.sha256(strict_json_dumps(record).encode("utf-8")).hexdigest()
    if digest != selected_candidate.get("candidate_record_sha256"):
        raise ValueError(
            "Selected candidate record digest differs from the selection binding."
        )
    if record.get("physical_inner_rim") != selected_candidate.get("physical_inner_rim"):
        raise ValueError("Selected candidate physical rim differs from its record.")
    return record


def _observation_sha256(record: Mapping[str, Any]) -> str:
    source = record.get("acquisition_source")
    value = source.get("source_observation_sha256") if isinstance(source, Mapping) else None
    text = str(value or "").strip().lower().removeprefix("sha256:")
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError("Acquisition candidate lacks its rim-observation SHA-256.")
    return text


def _default_observation_paths(
    root: Any, archive: Path, camera_serial: str
) -> tuple[Path, ...]:
    recording = str(root.attrs.get("recording_path") or "").strip()
    folders = [Path(recording).expanduser()] if recording else []
    folders.append(archive.parent.parent)
    paths: list[Path] = []
    for folder in folders:
        for pattern in _OBSERVATION_RELATIVE_PATHS:
            path = folder / _GEOMETRY_ASSETS / pattern.format(serial=camera_serial)
            if path not in paths:
                paths.append(path)
    return tuple(paths)


def validate_camera_scale_record(
    scale: Mapping[str, Any], candidate_record: Mapping[str, Any]
) -> dict[str, Any]:
    """Check a persisted scale against the exact selected candidate record."""

    if not isinstance(scale, Mapping):
        raise ValueError("Gate camera scale must be one object.")
    _, _, rim_radius = _circle(
        candidate_record.get("physical_inner_rim"), label="physical_inner_rim"
    )
    accepted = _finite_positive(scale.get("accepted_radius_px"), label="accepted_radius_px")
    physical_mm = _finite_positive(
        scale.get("physical_radius_mm"), label="physical_radius_mm"
    )
    ppm = _finite_positive(scale.get("pixels_per_mm"), label="pixels_per_mm")
    expected = {
        "schema_id": CAMERA_SCALE_SCHEMA_ID,
        "schema_version": CAMERA_SCALE_SCHEMA_VERSION,
        "source": CAMERA_SCALE_SOURCE,
        "derivation": CAMERA_SCALE_DERIVATION,
        "target_plane": "dish_top_rim",
        "coordinate_space": "camera_native_pixels",
        "source_observation_sha256": _observation_sha256(candidate_record),
    }
    for key, value in expected.items():
        if scale.get(key) != value:
            raise ValueError(f"Gate camera scale {key} is not the expected value.")
    if not _same(accepted, rim_radius):
        raise ValueError(
            "Camera scale radius differs from the selected physical inner rim."
        )
    if not math.isclose(
        ppm, accepted / physical_mm, rel_tol=_SCALE_RELATIVE_TOLERANCE, abs_tol=0.0
    ):
        raise ValueError("Camera pixels_per_mm disagrees with its stated derivation.")
    return json.loads(strict_json_dumps(dict(scale)))


def resolve_rim_observation_camera_scale(
    root: Any,
    archive: Path,
    candidate_record: Mapping[str, Any],
    *,
    rim_observation_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read and verify the rig camera scale from the candidate's observation."""

    expected_sha = _observation_sha256(candidate_record)
    arena = candidate_record.get("arena_binding")
    serial = str(arena.get("camera_serial") if isinstance(arena, Mapping) else "")
    paths = (
        (Path(rim_observation_path).expanduser(),)
        if rim_observation_path is not None
        else _default_observation_paths(root, archive, serial)
    )
    chosen: tuple[Path, bytes] | None = None
    for path in paths:
        if not path.is_file():
            continue
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() == expected_sha:
            chosen = (path.resolve(), payload)
            break
    if chosen is None:
        raise ValueError(
            "No rim observation matching the selected candidate's "
            f"source_observation_sha256 was found (looked at {[str(p) for p in paths]})."
        )
    observation = json.loads(chosen[1].decode("utf-8"))
    boundary = observation.get("accepted_inner_rim_boundary")
    x, y, radius = _circle(boundary, label="accepted_inner_rim_boundary")
    rim_x, rim_y, rim_radius = _circle(
        candidate_record.get("physical_inner_rim"), label="physical_inner_rim"
    )
    if not (_same(x, rim_x) and _same(y, rim_y) and _same(radius, rim_radius)):
        raise ValueError(
            "Rim observation boundary differs from the candidate physical inner rim."
        )
    camera_scale = boundary.get("camera_scale") if isinstance(boundary, Mapping) else None
    if not isinstance(camera_scale, Mapping):
        raise ValueError("Rim observation lacks accepted_inner_rim_boundary.camera_scale.")
    if (
        camera_scale.get("derivation") != CAMERA_SCALE_DERIVATION
        or camera_scale.get("target_plane") != "dish_top_rim"
        or camera_scale.get("coordinate_space") != "camera_native_pixels"
    ):
        raise ValueError("Rim observation camera scale is not a dish top-rim scale.")
    scale = {
        "schema_id": CAMERA_SCALE_SCHEMA_ID,
        "schema_version": CAMERA_SCALE_SCHEMA_VERSION,
        "source": CAMERA_SCALE_SOURCE,
        "derivation": CAMERA_SCALE_DERIVATION,
        "target_plane": "dish_top_rim",
        "coordinate_space": "camera_native_pixels",
        "source_observation_sha256": expected_sha,
        "source_observation_artifact_id": observation.get("artifact_id"),
        "accepted_radius_px": float(camera_scale.get("accepted_radius_px")),
        "physical_radius_mm": float(camera_scale.get("physical_radius_mm")),
        "pixels_per_mm": float(camera_scale.get("pixels_per_mm")),
    }
    return validate_camera_scale_record(scale, candidate_record)


def build_gate_margin_record(
    *,
    margin_mm: float,
    selected_candidate: Mapping[str, Any],
    candidate_record: Mapping[str, Any],
    camera_scale: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the exact persisted margin binding and effective gate circle."""

    margin = normalize_margin_mm(margin_mm)
    scale = validate_camera_scale_record(camera_scale, candidate_record)
    x, y, rim_radius = _circle(
        selected_candidate.get("physical_inner_rim"), label="physical_inner_rim"
    )
    _, _, region_radius = _circle(
        selected_candidate.get("valid_detection_region"),
        label="valid_detection_region",
    )
    margin_px = margin * float(scale["pixels_per_mm"])
    return {
        "schema_id": GATE_MARGIN_SCHEMA_ID,
        "schema_version": GATE_MARGIN_SCHEMA_VERSION,
        "margin_mm": margin,
        "unit": "mm",
        "base_circle": MARGIN_BASE_CIRCLE,
        "derivation": MARGIN_DERIVATION,
        "camera_scale": scale,
        "pixels_per_mm": float(scale["pixels_per_mm"]),
        "base_radius_px": rim_radius,
        "margin_px": margin_px,
        "gate_center_px": {"x": x, "y": y},
        "gate_radius_px": rim_radius + margin_px,
        "replaced_valid_detection_region_radius_px": region_radius,
    }


def margin_gate_geometry(margin: Mapping[str, Any]) -> dict[str, Any]:
    """Effective gate region persisted as ``gate_geometry`` on a margin gate."""

    return {
        "coordinate_space": "camera_native_pixels",
        "purpose": "bounding_box_centroid_detection_gating",
        "offset_direction": "outward",
        "derivation": MARGIN_DERIVATION,
        "geometry": {
            "type": "circle",
            "center_px": dict(margin["gate_center_px"]),
            "radius_px": float(margin["gate_radius_px"]),
        },
    }


__all__ = [
    "GATE_MARGIN_SCHEMA_ID",
    "build_gate_margin_record",
    "margin_gate_geometry",
    "normalize_margin_mm",
    "resolve_rim_observation_camera_scale",
    "selected_acquisition_candidate_record",
    "validate_camera_scale_record",
]
