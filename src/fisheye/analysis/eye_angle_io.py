"""Logical readers for Palette eye-angle analysis runs.

Eye-angle consumers should read through this module rather than hard-coding
physical Zarr paths. It exposes the same logical ROI/frame angle, QA, vector,
and support tables for hierarchical-v1 runs and compact-dense-v2 runs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import zarr

from .eye_angle_schema import (
    EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2,
    EYE_ANGLE_LAYOUT_HIERARCHICAL_V1,
    EYE_ANGLE_RUN_PARENT,
    is_current_eye_angle_run_contract,
    is_supported_legacy_eye_angle_run,
    validate_eye_angle_compact_run,
)
from ..shared.json_safety import decode_null_terminated_text
from ..shared.zarr_helpers import (
    first_array_length as _shared_first_array_length,
    first_array_length_in_group as _first_array_length_in_group,
    normalize_zarr_path as _normalize_path,
    read_zarr_array_mapping,
    safe_int as _safe_int,
    zarr_attrs_dict as _attrs_dict,
    zarr_child_group as _child_group,
    zarr_group_keys as _group_keys,
)
from ..shared.zarr_run_completion import (
    is_run_complete_in_parent,
    is_run_selector_eligible,
    resolve_latest_complete_run_name,
)


EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1 = (
    "eye_angle_selector_eligible_v1"
)
EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1 = (
    "eye_angle_selector_ineligible_canary_v1"
)


EYE_ANGLE_TIMESERIES_COLUMNS: tuple[str, ...] = (
    "left_eye_angle_deg",
    "left_eye_angle_deg_smoothed",
    "right_eye_angle_deg",
    "right_eye_angle_deg_smoothed",
    "vergence_eye_angle_deg",
    "vergence_eye_angle_deg_smoothed",
    "left_major_signed_deg",
    "left_major_signed_deg_smoothed",
    "right_major_signed_deg",
    "right_major_signed_deg_smoothed",
    "vergence_major_signed_deg",
    "vergence_major_signed_deg_smoothed",
    "version_major_deg",
    "version_major_deg_smoothed",
    "left_gaze_signed_deg",
    "left_gaze_signed_deg_smoothed",
    "right_gaze_signed_deg",
    "right_gaze_signed_deg_smoothed",
    "left_minor_signed_deg",
    "left_minor_signed_deg_smoothed",
    "right_minor_signed_deg",
    "right_minor_signed_deg_smoothed",
    "left_nasal_gaze_deg",
    "left_nasal_gaze_deg_smoothed",
    "right_nasal_gaze_deg",
    "right_nasal_gaze_deg_smoothed",
    "mean_eye_vergence_gaze_deg",
    "mean_eye_vergence_gaze_deg_smoothed",
    "vergence_gaze_deg",
    "vergence_gaze_deg_smoothed",
    "vergence_gaze_signed_deg",
    "vergence_gaze_signed_deg_smoothed",
    "version_gaze_deg",
    "version_gaze_deg_smoothed",
    "left_centroid_deg",
    "left_centroid_deg_smoothed",
    "right_centroid_deg",
    "right_centroid_deg_smoothed",
    "vergence_centroid_deg",
    "vergence_centroid_deg_smoothed",
)

EYE_ANGLE_ROW_COUNT_COLUMNS: tuple[str, ...] = (
    "vergence_eye_angle_deg",
    "vergence_eye_angle_deg_smoothed",
    "left_eye_angle_deg",
    "left_eye_angle_deg_smoothed",
    "mean_eye_vergence_gaze_deg",
    "mean_eye_vergence_gaze_deg_smoothed",
    "left_gaze_signed_deg",
    "left_gaze_signed_deg_smoothed",
    "left_nasal_gaze_deg",
    "left_nasal_gaze_deg_smoothed",
    "left_minor_signed_deg",
    "left_deg",
)


class EyeAngleIOError(ValueError):
    """Raised when an eye-angle run cannot be resolved or loaded."""


@dataclass(frozen=True)
class EyeAngleRunOption:
    """One selectable eye-angle run."""

    run_name: str
    run_path: str
    label: str
    schema_version: Optional[int]
    preferred_angle_family: Optional[str]
    preferred_eye_axis: Optional[str]
    row_axis: Optional[str]
    n_rows: int
    is_latest: bool
    attrs: Mapping[str, Any]


@dataclass(frozen=True)
class EyeAngleRunTables:
    """Logical view over one eye-angle run."""

    run_name: str
    run_path: str
    attrs: Mapping[str, Any]
    roi: Mapping[str, np.ndarray]
    frame: Mapping[str, np.ndarray]
    qa_roi: Mapping[str, np.ndarray]
    qa_frame: Mapping[str, np.ndarray]
    support: Mapping[str, np.ndarray]
    source_paths: Mapping[str, str]

    @property
    def schema_version(self) -> int:
        return int(self.attrs.get("schema_version", 0) or 0)

    @property
    def row_axis(self) -> Optional[str]:
        value = self.attrs.get("row_axis")
        return str(value) if value is not None else None

    def angle_arrays(self, row_axis: str) -> Mapping[str, np.ndarray]:
        if row_axis == "frame":
            return self.frame
        if row_axis == "roi":
            return self.roi
        raise EyeAngleIOError(f"Unsupported eye-angle row axis {row_axis!r}; expected 'frame' or 'roi'.")

    def qa_arrays(self, row_axis: str) -> Mapping[str, np.ndarray]:
        if row_axis == "frame":
            return self.qa_frame
        if row_axis == "roi":
            return self.qa_roi
        raise EyeAngleIOError(f"Unsupported eye-angle QA row axis {row_axis!r}; expected 'frame' or 'roi'.")


@dataclass(frozen=True)
class EyeAngleSeriesCatalog:
    """Metadata-only inventory for a selectable row representation."""

    run_name: str
    run_path: str
    row_axis: str
    row_count: int
    time_start_s: float
    time_stop_s: float
    angle_channels: tuple[str, ...]
    channel_representations: Mapping[str, str]
    qa_channels: tuple[str, ...]
    attrs: Mapping[str, Any]


@dataclass(frozen=True)
class EyeAngleSeriesWindow:
    """Bounded logical angle and QA projection from one eye-angle run."""

    catalog: EyeAngleSeriesCatalog
    time_seconds: np.ndarray
    frame_indices: np.ndarray
    angles: Mapping[str, np.ndarray]
    qa: Mapping[str, np.ndarray]
    source_paths: Mapping[str, str]


def first_array_length(arrays: Mapping[str, np.ndarray], names: tuple[str, ...] = EYE_ANGLE_ROW_COUNT_COLUMNS) -> int:
    """Return the first non-scalar array length found among candidate names."""

    return _shared_first_array_length(arrays, names)


def optional_1d_array(arrays: Mapping[str, np.ndarray], name: str, *, length: Optional[int] = None) -> Optional[np.ndarray]:
    """Return a 1D array if present and length-compatible."""

    values = arrays.get(name)
    if values is None or values.ndim != 1:
        return None
    if length is not None and int(values.shape[0]) != int(length):
        return None
    return values


def _layout(attrs: Mapping[str, Any]) -> str:
    return str(attrs.get("layout") or attrs.get("storage_layout") or EYE_ANGLE_LAYOUT_HIERARCHICAL_V1)


def _require_eye_angle_contract_identity(
    attrs: Mapping[str, Any],
    *,
    legacy_compatibility: bool,
) -> bool:
    """Require current v7, or one explicitly enabled closed legacy identity."""

    if is_current_eye_angle_run_contract(attrs):
        return True
    if legacy_compatibility and is_supported_legacy_eye_angle_run(attrs):
        return False
    identity = (
        attrs.get("schema_id"),
        attrs.get("schema_version"),
        attrs.get("layout"),
    )
    raise EyeAngleIOError(
        "Eye-angle run contract is not maintained compact v7; known v2-v6 "
        f"layouts require legacy_compatibility=True, got {identity!r}."
    )


def _require_eye_angle_payload_contract(
    run_group: Any,
    *,
    legacy_compatibility: bool,
) -> None:
    """Validate the exact current payload while keeping legacy parsing isolated."""

    attrs = _attrs_dict(run_group)
    if not _require_eye_angle_contract_identity(
        attrs,
        legacy_compatibility=legacy_compatibility,
    ):
        return
    issues = validate_eye_angle_compact_run(run_group)
    from .eye_angle_analysis import validate_eye_angle_persisted_contract_manifests

    manifest_errors = validate_eye_angle_persisted_contract_manifests(attrs)
    if issues or manifest_errors:
        details = "; ".join(
            [
                *(f"{issue.code}:{issue.path}:{issue.message}" for issue in issues),
                *(f"persisted_manifest:{error}" for error in manifest_errors),
            ]
        )
        raise EyeAngleIOError(f"Exact compact eye-angle v7 validation failed: {details}")


def _logical_source_path(tables: "EyeAngleRunTables", logical_path: str) -> str:
    return tables.source_paths.get(logical_path, logical_path)


def _channel_names(index_group: Any | None, *, expected_count: int | None = None) -> list[str]:
    if index_group is None:
        return []

    attrs = _attrs_dict(index_group)
    for attr_name in ("channel_names", "names", "field_names"):
        raw_names = attrs.get(attr_name)
        if isinstance(raw_names, (list, tuple)):
            names = [str(decode_null_terminated_text(value)) for value in raw_names]
            if names:
                return names[:expected_count] if expected_count is not None else names

    for array_name in ("name", "channel_name", "field_name"):
        try:
            if array_name not in index_group:
                continue
            values = np.asarray(index_group[array_name][:])
        except Exception:
            continue
        if values.ndim >= 2 and values.dtype.kind in {"u", "i"}:
            iter_values = values.reshape(values.shape[0], -1)
        else:
            iter_values = values.reshape(-1)
        names = [str(decode_null_terminated_text(value)) for value in iter_values]
        names = [name for name in names if name]
        if names:
            return names[:expected_count] if expected_count is not None else names
    return []


def _channel_text_values(
    index_group: Any | None,
    array_name: str,
    *,
    expected_count: int,
) -> list[str]:
    if index_group is None:
        return [""] * int(expected_count)
    try:
        if array_name not in index_group:
            return [""] * int(expected_count)
        values = np.asarray(index_group[array_name][:])
    except Exception:
        return [""] * int(expected_count)
    if values.ndim >= 2 and values.dtype.kind in {"u", "i"}:
        iter_values = values.reshape(values.shape[0], -1)
    else:
        iter_values = values.reshape(-1)
    decoded = [str(decode_null_terminated_text(value)) for value in iter_values]
    if len(decoded) != int(expected_count):
        return [""] * int(expected_count)
    return decoded


def _channel_availability(
    index_group: Any | None,
    *,
    array_name: str,
    expected_count: int,
) -> np.ndarray:
    if index_group is None:
        return np.ones(int(expected_count), dtype=bool)
    try:
        if array_name not in index_group:
            return np.ones(int(expected_count), dtype=bool)
        values = np.asarray(index_group[array_name][:], dtype=bool).reshape(-1)
    except Exception:
        return np.ones(int(expected_count), dtype=bool)
    if int(values.shape[0]) != int(expected_count):
        raise EyeAngleIOError(
            f"Channel availability array {array_name!r} has {values.shape[0]} rows; "
            f"expected {expected_count}."
        )
    return values


def _dense_channel_mapping(
    run_group: zarr.Group,
    *,
    data_name: str,
    index_name: str,
    run_path: str,
    logical_prefix: str,
    available_name: str,
    source_paths: dict[str, str],
) -> dict[str, np.ndarray]:
    if data_name not in run_group:
        return {}
    data = np.asarray(run_group[data_name][:])
    if data.ndim != 2:
        raise EyeAngleIOError(f"{run_path}/{data_name} must be a 2D dense channel array.")
    index_group = _child_group(run_group, index_name)
    names = _channel_names(index_group, expected_count=int(data.shape[1]))
    if not names:
        raise EyeAngleIOError(f"{run_path}/{data_name} is missing channel names in {index_name}.")
    if len(names) != int(data.shape[1]):
        raise EyeAngleIOError(
            f"{run_path}/{data_name} has {data.shape[1]} channels but "
            f"{index_name} names {len(names)} channels."
        )
    available = _channel_availability(index_group, array_name=available_name, expected_count=int(data.shape[1]))

    arrays: dict[str, np.ndarray] = {}
    for channel_idx, name in enumerate(names):
        if not bool(available[channel_idx]):
            continue
        arrays[name] = np.asarray(data[:, channel_idx])
        source_paths[f"{run_path}/{logical_prefix}/{name}"] = f"{run_path}/{data_name}[:,{channel_idx}]"
    return arrays


def _dense_vector_mapping(
    run_group: zarr.Group,
    *,
    data_name: str,
    index_name: str,
    run_path: str,
    logical_prefix: str,
    available_name: str,
    source_paths: dict[str, str],
) -> dict[str, np.ndarray]:
    if data_name not in run_group:
        return {}
    data = np.asarray(run_group[data_name][:])
    if data.ndim != 3 or int(data.shape[2]) != 2:
        raise EyeAngleIOError(f"{run_path}/{data_name} must have shape (rows, channels, 2).")
    index_group = _child_group(run_group, index_name)
    names = _channel_names(index_group, expected_count=int(data.shape[1]))
    if not names:
        raise EyeAngleIOError(f"{run_path}/{data_name} is missing channel names in {index_name}.")
    if len(names) != int(data.shape[1]):
        raise EyeAngleIOError(
            f"{run_path}/{data_name} has {data.shape[1]} channels but "
            f"{index_name} names {len(names)} channels."
        )
    available = _channel_availability(index_group, array_name=available_name, expected_count=int(data.shape[1]))

    arrays: dict[str, np.ndarray] = {}
    for channel_idx, name in enumerate(names):
        if not bool(available[channel_idx]):
            continue
        arrays[name] = np.asarray(data[:, channel_idx, :])
        source_paths[f"{run_path}/{logical_prefix}/{name}"] = f"{run_path}/{data_name}[:,{channel_idx},:]"
    return arrays


_COMPACT_COLUMN_FAMILIES: dict[str, tuple[str, str]] = {
    "angle": ("angles", "angle_channel_index"),
    "qa": ("qa", "qa_channel_index"),
}


def read_compact_axis_columns(
    run_group: Any,
    *,
    family: str,
    axis: str,
    names: Sequence[str],
    row_windows: Sequence[slice] | None = None,
) -> dict[str, np.ndarray]:
    """Read named scalar columns from one compact eye-angle axis.

    ``family`` is ``"angle"`` or ``"qa"`` and ``axis`` is ``"roi"`` or
    ``"frame"``. The dense arrays carry the union of both axes' channels, so a
    channel absent on ``axis`` is a NaN/0 placeholder column; it is refused
    here rather than returned. ``row_windows`` reads each window full-width and
    concatenates them; ``None`` reads every row.
    """

    if family not in _COMPACT_COLUMN_FAMILIES:
        raise EyeAngleIOError(f"Unknown compact eye-angle column family {family!r}.")
    if axis not in {"roi", "frame"}:
        raise EyeAngleIOError(f"Unknown compact eye-angle row axis {axis!r}.")
    suffix, index_name = _COMPACT_COLUMN_FAMILIES[family]
    data_name = f"{axis}_{suffix}"
    if data_name not in run_group or index_name not in run_group:
        raise EyeAngleIOError(f"Eye-angle run lacks compact {data_name}/{index_name}.")
    data = run_group[data_name]
    if len(data.shape) != 2:
        raise EyeAngleIOError(f"Compact {data_name} must be a 2D dense channel array.")
    channel_count = int(data.shape[1])
    index_group = run_group[index_name]
    if "name" not in index_group:
        raise EyeAngleIOError(f"Channel index {index_name!r} is missing its name array.")
    channel_names = [
        str(decode_null_terminated_text(value)) for value in np.asarray(index_group["name"][:])
    ]
    if len(channel_names) != channel_count:
        raise EyeAngleIOError(
            f"{index_name} names {len(channel_names)} channels for "
            f"{channel_count} {data_name} columns."
        )
    if any(not name for name in channel_names) or len(set(channel_names)) != len(channel_names):
        raise EyeAngleIOError(f"{index_name} names are empty or duplicated.")
    available_name = f"{axis}_available"
    if available_name not in index_group:
        raise EyeAngleIOError(f"{index_name} is missing {available_name}.")
    available = np.asarray(index_group[available_name][:], dtype=bool).reshape(-1)
    if int(available.shape[0]) != channel_count:
        raise EyeAngleIOError(
            f"{index_name}/{available_name} has {available.shape[0]} rows; "
            f"expected {channel_count}."
        )

    requested = list(names)
    missing = [name for name in requested if name not in channel_names]
    if missing:
        raise EyeAngleIOError(f"{data_name} is missing required channels: {missing}.")
    indexes = [channel_names.index(name) for name in requested]
    placeholders = [name for name, index in zip(requested, indexes) if not bool(available[index])]
    if placeholders:
        raise EyeAngleIOError(
            f"{data_name} columns {placeholders} are placeholders: "
            f"{index_name}/{available_name} is False for them."
        )

    if row_windows is None:
        try:
            packed = np.asarray(data.get_orthogonal_selection((slice(None), indexes)))
        except (AttributeError, TypeError, IndexError):
            packed = np.column_stack([np.asarray(data[:, index]) for index in indexes])
        if packed.ndim == 1:
            packed = packed.reshape(-1, 1)
        return {name: np.asarray(packed[:, position]) for position, name in enumerate(requested)}

    pieces: dict[str, list[np.ndarray]] = {name: [] for name in requested}
    for row_window in row_windows:
        # One bounded full-width row read per sampled window keeps network
        # round trips low; column selection happens in memory.
        block = np.asarray(data[row_window, :])
        for name, index in zip(requested, indexes):
            pieces[name].append(np.asarray(block[:, index]))
    return {
        name: np.concatenate(values, axis=0) if values else np.asarray([], dtype=data.dtype)
        for name, values in pieces.items()
    }


def _compact_dense_tables(
    run_group: zarr.Group,
    *,
    resolved_run: str,
    run_path: str,
    attrs: Mapping[str, Any],
) -> "EyeAngleRunTables":
    source_paths: dict[str, str] = {
        "run": run_path,
        "angles/roi": f"{run_path}/roi_angles",
        "angles/frame": f"{run_path}/frame_angles",
        "qa/roi": f"{run_path}/roi_qa",
        "qa/frame": f"{run_path}/frame_qa",
        "support": f"{run_path}/support",
        "angle_channel_index": f"{run_path}/angle_channel_index",
        "qa_channel_index": f"{run_path}/qa_channel_index",
        "vector_channel_index": f"{run_path}/vector_channel_index",
    }
    roi = _dense_channel_mapping(
        run_group,
        data_name="roi_angles",
        index_name="angle_channel_index",
        run_path=run_path,
        logical_prefix="angles/roi",
        available_name="roi_available",
        source_paths=source_paths,
    )
    frame = _dense_channel_mapping(
        run_group,
        data_name="frame_angles",
        index_name="angle_channel_index",
        run_path=run_path,
        logical_prefix="angles/frame",
        available_name="frame_available",
        source_paths=source_paths,
    )
    roi.update(
        _dense_vector_mapping(
            run_group,
            data_name="roi_vectors",
            index_name="vector_channel_index",
            run_path=run_path,
            logical_prefix="angles/roi",
            available_name="roi_available",
            source_paths=source_paths,
        )
    )
    frame.update(
        _dense_vector_mapping(
            run_group,
            data_name="frame_vectors",
            index_name="vector_channel_index",
            run_path=run_path,
            logical_prefix="angles/frame",
            available_name="frame_available",
            source_paths=source_paths,
        )
    )
    if not roi and not frame:
        raise EyeAngleIOError(f"Eye-angle compact run {resolved_run!r} is missing roi_angles and frame_angles.")

    qa_roi = _dense_channel_mapping(
        run_group,
        data_name="roi_qa",
        index_name="qa_channel_index",
        run_path=run_path,
        logical_prefix="qa/roi",
        available_name="roi_available",
        source_paths=source_paths,
    )
    qa_frame = _dense_channel_mapping(
        run_group,
        data_name="frame_qa",
        index_name="qa_channel_index",
        run_path=run_path,
        logical_prefix="qa/frame",
        available_name="frame_available",
        source_paths=source_paths,
    )
    support = read_zarr_array_mapping(
        _child_group(run_group, "support"),
        physical_prefix=f"{run_path}/support",
        source_paths=source_paths,
    )

    return EyeAngleRunTables(
        run_name=resolved_run,
        run_path=run_path,
        attrs=attrs,
        roi=roi,
        frame=frame,
        qa_roi=qa_roi,
        qa_frame=qa_frame,
        support=support,
        source_paths=source_paths,
    )


def _eye_angle_option_label(
    *,
    run_name: str,
    schema_version: Optional[int],
    preferred_angle_family: Optional[str],
    preferred_eye_axis: Optional[str],
    row_axis: Optional[str],
    n_rows: int,
    is_latest: bool,
) -> str:
    pieces = [run_name]
    if schema_version is not None:
        pieces.append(f"schema v{schema_version}")
    if preferred_angle_family or preferred_eye_axis:
        pieces.append(f"{preferred_angle_family or 'unknown'} / {preferred_eye_axis or 'unknown axis'}")
    if row_axis:
        pieces.append(str(row_axis))
    pieces.append(f"{n_rows} rows")
    if is_latest:
        pieces.append("latest")
    return " | ".join(pieces)


def _resolve_eye_angle_run_for_profile(
    root: zarr.Group,
    run_name: str | None = None,
    *,
    legacy_compatibility: bool = False,
    expected_selector_eligible: bool,
) -> tuple[zarr.Group, str, str]:
    """Resolve one exact lifecycle profile without cross-profile fallback."""

    parent = root.get(EYE_ANGLE_RUN_PARENT)
    if parent is None:
        raise EyeAngleIOError("No analysis/eye_angle_runs group found.")

    if (
        not expected_selector_eligible
        and (run_name is None or str(run_name).strip().lower() in {"", "latest"})
    ):
        raise EyeAngleIOError(
            "Selector-ineligible eye-angle authority requires one explicit run; "
            "latest discovery is forbidden."
        )
    if run_name is None or str(run_name).strip().lower() in {"", "latest"}:
        selected = resolve_latest_complete_run_name(
            parent,
            legacy_default=legacy_compatibility,
        )
        if selected is None:
            raise EyeAngleIOError(
                "No stable complete selector-eligible eye-angle run is selected; "
                "selector activation may be in progress."
            )
        resolved = selected
    else:
        normalized = _normalize_path(str(run_name).strip())
        parts = normalized.split("/")
        if normalized.startswith(EYE_ANGLE_RUN_PARENT + "/") and len(parts) == 3:
            resolved = parts[2]
        elif "/" in normalized:
            raise EyeAngleIOError(
                "Explicit eye-angle selection must be one run name or exactly "
                "analysis/eye_angle_runs/<run>; descendant and alias paths are invalid."
            )
        else:
            resolved = parts[-1]

    if not resolved or resolved not in parent:
        raise EyeAngleIOError(f"Eye-angle run {run_name!r} not found in analysis/eye_angle_runs.")
    run_group = parent[resolved]
    if not is_run_complete_in_parent(
        parent,
        run_group,
        legacy_default=legacy_compatibility,
    ):
        raise EyeAngleIOError(f"Eye-angle run {resolved!r} is not complete.")
    observed_eligible = run_group.attrs.get("stage_selector_eligible")
    lifecycle_matches = observed_eligible is expected_selector_eligible
    if (
        expected_selector_eligible
        and legacy_compatibility
        and "stage_selector_eligible" not in run_group.attrs
    ):
        lifecycle_matches = True
    if not lifecycle_matches:
        expected = "eligible" if expected_selector_eligible else "ineligible"
        raise EyeAngleIOError(
            f"Eye-angle run {resolved!r} is not selector-{expected}."
        )
    _require_eye_angle_contract_identity(
        _attrs_dict(run_group),
        legacy_compatibility=legacy_compatibility,
    )
    run_path = f"{EYE_ANGLE_RUN_PARENT}/{resolved}"
    return run_group, str(resolved), run_path


def resolve_eye_angle_run(
    root: zarr.Group,
    run_name: str | None = None,
    *,
    legacy_compatibility: bool = False,
) -> tuple[zarr.Group, str, str]:
    """Resolve one complete eligible eye-angle run by name, path, or selector."""

    return _resolve_eye_angle_run_for_profile(
        root,
        run_name,
        legacy_compatibility=legacy_compatibility,
        expected_selector_eligible=True,
    )


def resolve_completed_ineligible_eye_angle_run(
    root: zarr.Group,
    run_name: str,
) -> tuple[zarr.Group, str, str]:
    """Resolve one exact completed canary; never inspect a selector."""

    return _resolve_eye_angle_run_for_profile(
        root,
        run_name,
        legacy_compatibility=False,
        expected_selector_eligible=False,
    )


def load_eye_angle_run_tables(
    root: zarr.Group,
    *,
    run_name: str | None = None,
    legacy_compatibility: bool = False,
    authority_profile_id: str = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
) -> EyeAngleRunTables:
    """Load logical angle, QA, and support arrays for one eye-angle run.

    The default profile resolves selector-eligible runs only.  The
    selector-ineligible canary profile reads one exact named complete
    candidate, never a selector, and never with legacy compatibility.
    """

    if authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1:
        if legacy_compatibility:
            raise EyeAngleIOError(
                "Selector-ineligible eye-angle authority cannot be combined with "
                "legacy compatibility."
            )
        if not isinstance(run_name, str):
            raise EyeAngleIOError(
                "Selector-ineligible eye-angle authority requires one explicit run; "
                "latest discovery is forbidden."
            )
        run_group, resolved_run, run_path = resolve_completed_ineligible_eye_angle_run(
            root,
            run_name,
        )
    elif authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1:
        run_group, resolved_run, run_path = resolve_eye_angle_run(
            root,
            run_name,
            legacy_compatibility=legacy_compatibility,
        )
    else:
        raise EyeAngleIOError(
            f"Unsupported eye-angle authority profile {authority_profile_id!r}."
        )
    _require_eye_angle_payload_contract(
        run_group,
        legacy_compatibility=legacy_compatibility,
    )
    attrs = _attrs_dict(run_group)
    if _layout(attrs) == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
        return _compact_dense_tables(
            run_group,
            resolved_run=resolved_run,
            run_path=run_path,
            attrs=attrs,
        )

    source_paths: dict[str, str] = {
        "run": run_path,
        "angles/roi": f"{run_path}/angles/roi",
        "angles/frame": f"{run_path}/angles/frame",
        "qa/roi": f"{run_path}/qa/roi",
        "qa/frame": f"{run_path}/qa/frame",
        "support": f"{run_path}/support",
    }
    roi_group = _child_group(run_group, "angles/roi")
    frame_group = _child_group(run_group, "angles/frame")
    qa_roi_group = _child_group(run_group, "qa/roi")
    qa_frame_group = _child_group(run_group, "qa/frame")
    support_group = _child_group(run_group, "support")

    roi = read_zarr_array_mapping(
        roi_group,
        physical_prefix=f"{run_path}/angles/roi",
        source_paths=source_paths,
    )
    frame = read_zarr_array_mapping(
        frame_group,
        physical_prefix=f"{run_path}/angles/frame",
        source_paths=source_paths,
    )
    if not roi and not frame:
        raise EyeAngleIOError(f"Eye-angle run {resolved_run!r} is missing angles/roi and angles/frame arrays.")
    qa_roi = read_zarr_array_mapping(
        qa_roi_group,
        physical_prefix=f"{run_path}/qa/roi",
        source_paths=source_paths,
    )
    qa_frame = read_zarr_array_mapping(
        qa_frame_group,
        physical_prefix=f"{run_path}/qa/frame",
        source_paths=source_paths,
    )
    support = read_zarr_array_mapping(
        support_group,
        physical_prefix=f"{run_path}/support",
        source_paths=source_paths,
    )

    return EyeAngleRunTables(
        run_name=resolved_run,
        run_path=run_path,
        attrs=attrs,
        roi=roi,
        frame=frame,
        qa_roi=qa_roi,
        qa_frame=qa_frame,
        support=support,
        source_paths=source_paths,
    )


def _run_row_count(run_group: zarr.Group) -> int:
    attrs = _attrs_dict(run_group)
    if _layout(attrs) == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
        for name in ("roi_angles", "frame_angles"):
            try:
                if name in run_group:
                    shape = getattr(run_group[name], "shape", ())
                    if shape:
                        return int(shape[0])
            except Exception:
                continue
        return 0
    return _first_array_length_in_group(_child_group(run_group, "angles/roi"), EYE_ANGLE_ROW_COUNT_COLUMNS)


def discover_eye_angle_run_options(
    root: zarr.Group,
    *,
    legacy_compatibility: bool = False,
) -> list[EyeAngleRunOption]:
    """Return available eye-angle analysis runs from an open Zarr root."""

    parent = root.get(EYE_ANGLE_RUN_PARENT)
    if parent is None:
        return []

    latest = resolve_latest_complete_run_name(
        parent,
        legacy_default=legacy_compatibility,
    )
    options: list[EyeAngleRunOption] = []
    for run_name in _group_keys(parent):
        try:
            run_group = parent[run_name]
        except Exception:
            continue
        if not is_run_selector_eligible(run_group) or not is_run_complete_in_parent(
            parent,
            run_group,
            legacy_default=legacy_compatibility,
        ):
            continue
        attrs = _attrs_dict(run_group)
        try:
            _require_eye_angle_contract_identity(
                attrs,
                legacy_compatibility=legacy_compatibility,
            )
        except EyeAngleIOError:
            continue
        n_rows = _run_row_count(run_group)
        if n_rows <= 0:
            continue
        schema_version = _safe_int(attrs.get("schema_version"))
        preferred_angle_family = attrs.get("preferred_angle_family")
        preferred_eye_axis = attrs.get("preferred_eye_axis")
        row_axis = attrs.get("row_axis")
        is_latest = str(latest) == str(run_name)
        preferred_angle_family_str = (
            str(preferred_angle_family) if preferred_angle_family is not None else None
        )
        preferred_eye_axis_str = str(preferred_eye_axis) if preferred_eye_axis is not None else None
        row_axis_str = str(row_axis) if row_axis is not None else None
        run_path = f"{EYE_ANGLE_RUN_PARENT}/{run_name}"
        options.append(
            EyeAngleRunOption(
                run_name=str(run_name),
                run_path=run_path,
                label=_eye_angle_option_label(
                    run_name=str(run_name),
                    schema_version=schema_version,
                    preferred_angle_family=preferred_angle_family_str,
                    preferred_eye_axis=preferred_eye_axis_str,
                    row_axis=row_axis_str,
                    n_rows=n_rows,
                    is_latest=is_latest,
                ),
                schema_version=schema_version,
                preferred_angle_family=preferred_angle_family_str,
                preferred_eye_axis=preferred_eye_axis_str,
                row_axis=row_axis_str,
                n_rows=n_rows,
                is_latest=is_latest,
                attrs=attrs,
            )
        )

    return sorted(options, key=lambda item: (not item.is_latest, item.run_name))


def _inferred_representation(channel_name: str) -> str:
    name = str(channel_name)
    if "nasal_gaze" in name or "eye_vergence_gaze" in name:
        return "nasal_gaze"
    if "gaze" in name or "minor_signed" in name:
        return "gaze"
    if "major" in name:
        return "major_axis"
    if "centroid" in name:
        return "centroid"
    if "eye_angle" in name:
        return "eye_frame"
    return "other"


def _time_bounds_from_support(
    support_group: Any | None,
    *,
    row_axis: str,
    row_count: int,
    fps: float | None,
) -> tuple[float, float]:
    time_name = "frame_time_seconds" if row_axis == "frame" else "time_seconds"
    if support_group is not None:
        try:
            if time_name in support_group:
                values = support_group[time_name]
                if int(values.shape[0]) == int(row_count) and row_count > 0:
                    first = float(np.asarray(values[0]).reshape(-1)[0])
                    last = float(np.asarray(values[row_count - 1]).reshape(-1)[0])
                    if np.isfinite(first) and np.isfinite(last):
                        return min(first, last), max(first, last)
        except Exception:
            pass
    if fps is not None and fps > 0 and row_count > 0:
        return 0.0, float(row_count - 1) / float(fps)
    return 0.0, float(max(0, row_count - 1))


def catalog_eye_angle_series(
    root: zarr.Group,
    *,
    run_name: str | None = None,
    prefer_frame: bool = True,
    legacy_compatibility: bool = False,
    authority_profile_id: str = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
) -> EyeAngleSeriesCatalog:
    """Inspect selectable eye-angle channels without reading dense value arrays."""

    if authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1:
        if not isinstance(run_name, str):
            raise EyeAngleIOError(
                "Selector-ineligible eye cataloging requires one explicit run."
            )
        run_group, resolved_run, run_path = (
            resolve_completed_ineligible_eye_angle_run(root, run_name)
        )
    elif authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1:
        run_group, resolved_run, run_path = resolve_eye_angle_run(
            root,
            run_name,
            legacy_compatibility=legacy_compatibility,
        )
    else:
        raise EyeAngleIOError(
            f"Unsupported eye-angle authority profile {authority_profile_id!r}."
        )
    _require_eye_angle_payload_contract(
        run_group,
        legacy_compatibility=legacy_compatibility,
    )
    attrs = _attrs_dict(run_group)
    layout = _layout(attrs)
    support_group = _child_group(run_group, "support")

    if layout == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
        frame_array = run_group.get("frame_angles")
        roi_array = run_group.get("roi_angles")
        use_frame = bool(
            prefer_frame
            and frame_array is not None
            and len(getattr(frame_array, "shape", ())) == 2
            and int(frame_array.shape[0]) > 0
        )
        data_array = frame_array if use_frame else roi_array
        if data_array is None or len(getattr(data_array, "shape", ())) != 2:
            raise EyeAngleIOError(f"Eye-angle run {resolved_run!r} has no selectable dense angle array.")
        row_axis = "frame" if use_frame else "roi"
        row_count = int(data_array.shape[0])
        channel_count = int(data_array.shape[1])
        angle_index = _child_group(run_group, "angle_channel_index")
        names = _channel_names(angle_index, expected_count=channel_count)
        if len(names) != channel_count:
            raise EyeAngleIOError(
                f"{run_path} names {len(names)} angle channels for {channel_count} dense columns."
            )
        available = _channel_availability(
            angle_index,
            array_name="frame_available" if use_frame else "roi_available",
            expected_count=channel_count,
        )
        representations = _channel_text_values(
            angle_index,
            "representation",
            expected_count=channel_count,
        )
        angle_channels = tuple(name for index, name in enumerate(names) if bool(available[index]))
        channel_representations = {
            name: (representations[index] or _inferred_representation(name))
            for index, name in enumerate(names)
            if bool(available[index])
        }

        qa_name = "frame_qa" if use_frame else "roi_qa"
        qa_array = run_group.get(qa_name)
        qa_channels: tuple[str, ...] = ()
        if qa_array is not None and len(getattr(qa_array, "shape", ())) == 2:
            qa_count = int(qa_array.shape[1])
            qa_index = _child_group(run_group, "qa_channel_index")
            qa_names = _channel_names(qa_index, expected_count=qa_count)
            qa_available = _channel_availability(
                qa_index,
                array_name="frame_available" if use_frame else "roi_available",
                expected_count=qa_count,
            )
            qa_channels = tuple(
                name for index, name in enumerate(qa_names) if bool(qa_available[index])
            )
    else:
        frame_group = _child_group(run_group, "angles/frame")
        roi_group = _child_group(run_group, "angles/roi")
        frame_count = _first_array_length_in_group(frame_group, EYE_ANGLE_ROW_COUNT_COLUMNS)
        use_frame = bool(prefer_frame and frame_count > 0)
        row_axis = "frame" if use_frame else "roi"
        angle_group = frame_group if use_frame else roi_group
        row_count = frame_count if use_frame else _first_array_length_in_group(
            roi_group, EYE_ANGLE_ROW_COUNT_COLUMNS
        )
        angle_channels = tuple(
            name for name in _group_array_keys(angle_group) if name in EYE_ANGLE_TIMESERIES_COLUMNS
        )
        channel_representations = {
            name: _inferred_representation(name) for name in angle_channels
        }
        qa_group = _child_group(run_group, f"qa/{row_axis}")
        qa_channels = tuple(_group_array_keys(qa_group))

    fps_raw = attrs.get("fps")
    try:
        fps = float(fps_raw)
    except (TypeError, ValueError):
        fps = None
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        fps = None
    time_start_s, time_stop_s = _time_bounds_from_support(
        support_group,
        row_axis=row_axis,
        row_count=row_count,
        fps=fps,
    )
    return EyeAngleSeriesCatalog(
        run_name=resolved_run,
        run_path=run_path,
        row_axis=row_axis,
        row_count=row_count,
        time_start_s=time_start_s,
        time_stop_s=time_stop_s,
        angle_channels=angle_channels,
        channel_representations=channel_representations,
        qa_channels=qa_channels,
        attrs=attrs,
    )


def _group_array_keys(group: Any | None) -> list[str]:
    if group is None:
        return []
    array_keys = getattr(group, "array_keys", None)
    if not callable(array_keys):
        return []
    try:
        return sorted(str(name) for name in array_keys())
    except Exception:
        return []


def _bounded_row_selection(
    run_group: zarr.Group,
    catalog: EyeAngleSeriesCatalog,
    *,
    start_s: float | None,
    stop_s: float | None,
    max_rows: int,
) -> tuple[slice, np.ndarray, np.ndarray]:
    count = int(catalog.row_count)
    lo = catalog.time_start_s if start_s is None else float(start_s)
    hi = catalog.time_stop_s if stop_s is None else float(stop_s)
    if hi < lo:
        lo, hi = hi, lo
    lo = max(catalog.time_start_s, lo)
    hi = min(catalog.time_stop_s, hi)
    if count <= 0 or hi < lo:
        empty = np.asarray([], dtype=np.float64)
        return slice(0, 0), empty, np.asarray([], dtype=bool)

    support_group = _child_group(run_group, "support")
    time_name = "frame_time_seconds" if catalog.row_axis == "frame" else "time_seconds"
    time_array = None
    if support_group is not None:
        try:
            candidate = support_group.get(time_name)
            if candidate is not None and int(candidate.shape[0]) == count:
                time_array = candidate
        except Exception:
            time_array = None
    fps_raw = catalog.attrs.get("fps")
    try:
        fps = float(fps_raw)
    except (TypeError, ValueError):
        fps = float("nan")

    if catalog.row_axis == "frame" and np.isfinite(fps) and fps > 0:
        start_index = max(0, int(np.floor((lo - catalog.time_start_s) * fps)) - 2)
        stop_index = min(count, int(np.ceil((hi - catalog.time_start_s) * fps)) + 3)
    elif time_array is not None:
        all_times = np.asarray(time_array[:], dtype=np.float64).reshape(-1)
        start_index = int(np.searchsorted(all_times, lo, side="left"))
        stop_index = int(np.searchsorted(all_times, hi, side="right"))
    else:
        start_index = max(0, int(np.floor(lo - catalog.time_start_s)))
        stop_index = min(count, int(np.ceil(hi - catalog.time_start_s)) + 1)

    selected_rows = max(0, stop_index - start_index)
    if selected_rows > int(max_rows):
        raise EyeAngleIOError(
            f"Requested eye-angle window spans {selected_rows:,} rows; the read-only viewer limit "
            f"is {int(max_rows):,}. Select a shorter time window."
        )
    row_slice = slice(start_index, stop_index)
    if time_array is not None:
        times = np.asarray(time_array[row_slice], dtype=np.float64).reshape(-1)
    elif np.isfinite(fps) and fps > 0:
        times = catalog.time_start_s + np.arange(start_index, stop_index, dtype=np.float64) / fps
    else:
        times = catalog.time_start_s + np.arange(start_index, stop_index, dtype=np.float64)
    mask = np.isfinite(times) & (times >= lo) & (times <= hi)
    return row_slice, times, mask


def _dense_columns(
    array: Any,
    *,
    row_slice: slice,
    indexes: Sequence[int],
) -> np.ndarray:
    if not indexes:
        return np.empty((max(0, int(row_slice.stop or 0) - int(row_slice.start or 0)), 0))
    try:
        values = array.get_orthogonal_selection((row_slice, list(indexes)))
    except (AttributeError, TypeError, IndexError):
        values = np.column_stack([np.asarray(array[row_slice, index]) for index in indexes])
    result = np.asarray(values)
    if result.ndim == 1:
        result = result.reshape(-1, 1)
    return result


def load_eye_angle_series_rows(
    root: zarr.Group,
    *,
    run_name: str,
    start_row: int,
    stop_row: int,
    angle_channels: Sequence[str],
    qa_channels: Sequence[str] = (
        "valid_frame",
        "major_axis_marginal",
        "reason_codes",
    ),
    max_rows: int = 300_000,
    authority_profile_id: str = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
) -> EyeAngleSeriesWindow:
    """Read one exact bounded compact-v7 frame-row interval.

    This is the non-lossy export counterpart to the time-window reader below.
    Row bounds are half-open and never inferred from floating time values, so
    adjacent batches cannot overlap or omit a camera frame.  Maintained exports
    deliberately require the current frame axis and do not enter the legacy
    compatibility adapter.
    """

    if type(start_row) is not int or type(stop_row) is not int:
        raise EyeAngleIOError("Eye-angle row bounds must be exact integers.")
    if start_row < 0 or stop_row < start_row:
        raise EyeAngleIOError("Eye-angle row bounds must form a nonnegative half-open interval.")
    if type(max_rows) is not int or max_rows <= 0:
        raise EyeAngleIOError("Eye-angle row-window limit must be a positive exact integer.")
    if stop_row - start_row > max_rows:
        raise EyeAngleIOError(
            f"Requested eye-angle row window spans {stop_row - start_row:,} rows; "
            f"the bounded reader limit is {max_rows:,}."
        )

    catalog = catalog_eye_angle_series(
        root,
        run_name=run_name,
        prefer_frame=True,
        legacy_compatibility=False,
        authority_profile_id=authority_profile_id,
    )
    if catalog.row_axis != "frame":
        raise EyeAngleIOError(
            f"Eye-angle run {catalog.run_name!r} has no maintained frame-axis trace."
        )
    if stop_row > catalog.row_count:
        raise EyeAngleIOError(
            f"Eye-angle row stop {stop_row:,} exceeds frame count {catalog.row_count:,}."
        )
    requested_angles = tuple(dict.fromkeys(str(name) for name in angle_channels))
    if not requested_angles:
        raise EyeAngleIOError("At least one eye-angle channel must be requested.")
    missing_angles = [
        name for name in requested_angles if name not in catalog.angle_channels
    ]
    if missing_angles:
        raise EyeAngleIOError(
            f"Unavailable eye-angle channels: {', '.join(missing_angles)}"
        )
    requested_qa = tuple(dict.fromkeys(str(name) for name in qa_channels))
    missing_qa = [name for name in requested_qa if name not in catalog.qa_channels]
    if missing_qa:
        raise EyeAngleIOError(f"Unavailable eye-angle QA channels: {', '.join(missing_qa)}")

    if authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1:
        run_group, _resolved_run, run_path = (
            resolve_completed_ineligible_eye_angle_run(root, catalog.run_name)
        )
    elif authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1:
        run_group, _resolved_run, run_path = resolve_eye_angle_run(
            root,
            catalog.run_name,
            legacy_compatibility=False,
        )
    else:  # pragma: no cover - catalog rejects first.
        raise EyeAngleIOError(
            f"Unsupported eye-angle authority profile {authority_profile_id!r}."
        )
    row_slice = slice(start_row, stop_row)
    angle_array = run_group["frame_angles"]
    angle_index = _child_group(run_group, "angle_channel_index")
    all_angle_names = _channel_names(
        angle_index,
        expected_count=int(angle_array.shape[1]),
    )
    angle_indexes = [all_angle_names.index(name) for name in requested_angles]
    angle_values = _dense_columns(
        angle_array,
        row_slice=row_slice,
        indexes=angle_indexes,
    )
    angles = {
        name: np.asarray(angle_values[:, column_index])
        for column_index, name in enumerate(requested_angles)
    }

    qa_array = run_group["frame_qa"]
    qa_index = _child_group(run_group, "qa_channel_index")
    all_qa_names = _channel_names(qa_index, expected_count=int(qa_array.shape[1]))
    qa_indexes = [all_qa_names.index(name) for name in requested_qa]
    qa_values = _dense_columns(
        qa_array,
        row_slice=row_slice,
        indexes=qa_indexes,
    )
    qa = {
        name: np.asarray(qa_values[:, column_index])
        for column_index, name in enumerate(requested_qa)
    }

    support_group = _child_group(run_group, "support")
    if support_group is None or "frame_time_seconds" not in support_group:
        raise EyeAngleIOError(
            f"Eye-angle run {catalog.run_name!r} lacks support/frame_time_seconds."
        )
    times = np.asarray(
        support_group["frame_time_seconds"][row_slice],
        dtype=np.float64,
    ).reshape(-1)
    expected_rows = stop_row - start_row
    if times.shape != (expected_rows,) or not np.all(np.isfinite(times)):
        raise EyeAngleIOError(
            "Eye-angle frame-time coordinate is incomplete or non-finite."
        )
    frame_indices = np.arange(start_row, stop_row, dtype=np.int64)
    source_paths = {
        "run": run_path,
        "time_seconds": f"{run_path}/support/frame_time_seconds",
        **{
            f"angles/{name}": f"{run_path}/frame_angles[:,{index}]"
            for name, index in zip(requested_angles, angle_indexes, strict=True)
        },
        **{
            f"qa/{name}": f"{run_path}/frame_qa[:,{index}]"
            for name, index in zip(requested_qa, qa_indexes, strict=True)
        },
    }
    return EyeAngleSeriesWindow(
        catalog=catalog,
        time_seconds=times,
        frame_indices=frame_indices,
        angles=angles,
        qa=qa,
        source_paths=source_paths,
    )


@dataclass(frozen=True)
class EyeAngleMedianWindow:
    """Bounded frame-row median-filtered channels of one eye-angle run.

    ``available`` is False for runs that store no median-filtered arrays
    (every eye_angle_analysis.v5 run); then ``values`` is empty and
    ``procedure`` is None.  ``procedure`` is the run's recorded
    ``eye_angle_median_filter`` block (window in ms and frames, fps, rules).
    """

    available: bool
    procedure: Optional[Mapping[str, Any]]
    values: Mapping[str, np.ndarray]
    source_paths: Mapping[str, str]


def _resolve_run_for_profile_id(
    root: zarr.Group, run_name: str, authority_profile_id: str
) -> tuple[zarr.Group, str, str]:
    if authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1:
        return resolve_completed_ineligible_eye_angle_run(root, run_name)
    if authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1:
        return resolve_eye_angle_run(root, run_name, legacy_compatibility=False)
    raise EyeAngleIOError(f"Unsupported eye-angle authority profile {authority_profile_id!r}.")


def eye_angle_median_procedure(
    root: zarr.Group,
    *,
    run_name: str,
    authority_profile_id: str = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
) -> Optional[dict[str, Any]]:
    """Return the run's recorded median-filter procedure, or None when absent."""

    run_group, _resolved, _path = _resolve_run_for_profile_id(
        root, run_name, authority_profile_id
    )
    return _median_procedure(run_group)


def _median_procedure(run_group: Any) -> Optional[dict[str, Any]]:
    has_arrays = "frame_angles_median" in run_group
    procedure = run_group.attrs.get("eye_angle_median_filter")
    if not has_arrays and procedure is None:
        return None
    if not has_arrays or not isinstance(procedure, Mapping):
        raise EyeAngleIOError(
            "Eye-angle run stores median-filtered arrays and its procedure only "
            "together; one of them is missing."
        )
    return json.loads(json.dumps(dict(procedure)))


def load_eye_angle_median_rows(
    root: zarr.Group,
    *,
    run_name: str,
    start_row: int,
    stop_row: int,
    median_channels: Sequence[str],
    authority_profile_id: str = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
) -> EyeAngleMedianWindow:
    """Read median-filtered frame-row channels through ``median_channel_index``.

    Bounds are the same half-open frame rows as ``load_eye_angle_series_rows``.
    A run without median arrays returns ``available=False`` (not an error); a
    run with them must expose every requested channel on the frame axis.
    """

    if type(start_row) is not int or type(stop_row) is not int:
        raise EyeAngleIOError("Eye-angle row bounds must be exact integers.")
    if start_row < 0 or stop_row < start_row:
        raise EyeAngleIOError("Eye-angle row bounds must form a nonnegative half-open interval.")
    requested = tuple(dict.fromkeys(str(name) for name in median_channels))
    if not requested:
        raise EyeAngleIOError("At least one median channel must be requested.")
    run_group, _resolved, run_path = _resolve_run_for_profile_id(
        root, run_name, authority_profile_id
    )
    procedure = _median_procedure(run_group)
    if procedure is None:
        return EyeAngleMedianWindow(
            available=False, procedure=None, values={}, source_paths={}
        )
    data = run_group["frame_angles_median"]
    if stop_row > int(data.shape[0]):
        raise EyeAngleIOError(
            f"Median row stop {stop_row:,} exceeds frame count {int(data.shape[0]):,}."
        )
    index = _child_group(run_group, "median_channel_index")
    names = _channel_names(index, expected_count=int(data.shape[1]))
    frame_available = np.asarray(index["frame_available"][:], dtype=bool)
    missing = [name for name in requested if name not in names]
    unavailable = [
        name for name in requested if name in names and not frame_available[names.index(name)]
    ]
    if missing or unavailable:
        raise EyeAngleIOError(
            "Median channels are not stored on the frame axis: "
            f"missing={missing}, unavailable={unavailable}."
        )
    indexes = [names.index(name) for name in requested]
    columns = _dense_columns(data, row_slice=slice(start_row, stop_row), indexes=indexes)
    return EyeAngleMedianWindow(
        available=True,
        procedure=procedure,
        values={
            name: np.asarray(columns[:, position])
            for position, name in enumerate(requested)
        },
        source_paths={
            name: f"{run_path}/frame_angles_median[:,{column}]"
            for name, column in zip(requested, indexes, strict=True)
        },
    )


def load_eye_angle_series_window(
    root: zarr.Group,
    *,
    run_name: str | None = None,
    prefer_frame: bool = True,
    start_s: float | None = None,
    stop_s: float | None = None,
    angle_channels: Sequence[str] = (),
    qa_channels: Sequence[str] = (
        "valid_frame",
        "valid_left",
        "valid_right",
        "major_axis_marginal",
    ),
    max_rows: int = 300_000,
    legacy_compatibility: bool = False,
) -> EyeAngleSeriesWindow:
    """Read only requested columns from a bounded eye-angle time interval."""

    catalog = catalog_eye_angle_series(
        root,
        run_name=run_name,
        prefer_frame=prefer_frame,
        legacy_compatibility=legacy_compatibility,
    )
    run_group, _resolved_run, run_path = resolve_eye_angle_run(
        root,
        catalog.run_name,
        legacy_compatibility=legacy_compatibility,
    )
    requested_angles = tuple(dict.fromkeys(str(name) for name in angle_channels))
    missing_angles = [name for name in requested_angles if name not in catalog.angle_channels]
    if missing_angles:
        raise EyeAngleIOError(f"Unavailable eye-angle channels: {', '.join(missing_angles)}")
    requested_qa = tuple(
        name for name in dict.fromkeys(str(name) for name in qa_channels) if name in catalog.qa_channels
    )
    row_slice, times, time_mask = _bounded_row_selection(
        run_group,
        catalog,
        start_s=start_s,
        stop_s=stop_s,
        max_rows=max_rows,
    )
    source_paths: dict[str, str] = {"run": run_path}
    angles: dict[str, np.ndarray] = {}
    qa: dict[str, np.ndarray] = {}
    layout = _layout(catalog.attrs)
    if layout == EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2:
        use_frame = catalog.row_axis == "frame"
        angle_array_name = "frame_angles" if use_frame else "roi_angles"
        angle_array = run_group[angle_array_name]
        angle_index = _child_group(run_group, "angle_channel_index")
        all_angle_names = _channel_names(angle_index, expected_count=int(angle_array.shape[1]))
        indexes = [all_angle_names.index(name) for name in requested_angles]
        values = _dense_columns(angle_array, row_slice=row_slice, indexes=indexes)
        for column_index, name in enumerate(requested_angles):
            angles[name] = np.asarray(values[:, column_index])[time_mask]
            source_paths[f"angles/{name}"] = f"{run_path}/{angle_array_name}[:,{indexes[column_index]}]"

        qa_array_name = "frame_qa" if use_frame else "roi_qa"
        if requested_qa and qa_array_name in run_group:
            qa_array = run_group[qa_array_name]
            qa_index = _child_group(run_group, "qa_channel_index")
            all_qa_names = _channel_names(qa_index, expected_count=int(qa_array.shape[1]))
            qa_indexes = [all_qa_names.index(name) for name in requested_qa]
            qa_values = _dense_columns(qa_array, row_slice=row_slice, indexes=qa_indexes)
            for column_index, name in enumerate(requested_qa):
                qa[name] = np.asarray(qa_values[:, column_index])[time_mask]
                source_paths[f"qa/{name}"] = f"{run_path}/{qa_array_name}[:,{qa_indexes[column_index]}]"
    else:
        angle_group = _child_group(run_group, f"angles/{catalog.row_axis}")
        qa_group = _child_group(run_group, f"qa/{catalog.row_axis}")
        for name in requested_angles:
            angles[name] = np.asarray(angle_group[name][row_slice]).reshape(-1)[time_mask]
            source_paths[f"angles/{name}"] = f"{run_path}/angles/{catalog.row_axis}/{name}"
        for name in requested_qa:
            qa[name] = np.asarray(qa_group[name][row_slice]).reshape(-1)[time_mask]
            source_paths[f"qa/{name}"] = f"{run_path}/qa/{catalog.row_axis}/{name}"

    if catalog.row_axis == "frame":
        frame_indices = np.arange(
            int(row_slice.start or 0), int(row_slice.stop or 0), dtype=np.int64
        )[time_mask]
    else:
        support_group = _child_group(run_group, "support")
        if support_group is not None and "frame_indices" in support_group:
            frame_indices = np.asarray(
                support_group["frame_indices"][row_slice], dtype=np.int64
            ).reshape(-1)[time_mask]
            source_paths["frame_indices"] = f"{run_path}/support/frame_indices"
        else:
            frame_indices = np.arange(
                int(row_slice.start or 0), int(row_slice.stop or 0), dtype=np.int64
            )[time_mask]
    time_name = "frame_time_seconds" if catalog.row_axis == "frame" else "time_seconds"
    source_paths["time_seconds"] = f"{run_path}/support/{time_name}"
    return EyeAngleSeriesWindow(
        catalog=catalog,
        time_seconds=times[time_mask],
        frame_indices=frame_indices,
        angles=angles,
        qa=qa,
        source_paths=source_paths,
    )


def aligned_frame_values(
    values: np.ndarray,
    frames: np.ndarray,
    *,
    dtype: np.dtype | type,
    source_path: str,
) -> np.ndarray:
    """Return frame-indexed values with bounds checks."""

    frame_indices = np.asarray(frames, dtype=np.int64)
    if frame_indices.size == 0:
        return np.asarray([], dtype=dtype)
    if np.any(frame_indices < 0):
        raise EyeAngleIOError(f"{source_path} cannot be aligned to negative frame indices.")
    if int(np.max(frame_indices)) >= int(values.shape[0]):
        raise EyeAngleIOError(
            f"{source_path} length {values.shape[0]} cannot cover requested frame "
            f"{int(np.max(frame_indices))}."
        )
    return np.asarray(values[frame_indices], dtype=dtype)


def _candidate_eye_angle_source_identity(tables: EyeAngleRunTables) -> dict[str, Any]:
    """Name the exact candidate eye-angle attempt a consumer read.

    A selected run is identified by its name and path because the selector
    binds them.  A candidate has no selector, so its consumer records the
    profile it was read under, the lifecycle it had at read time, and the
    identity of that one publication: its publication owner, its method
    version, and the physical content digest the publisher recorded.  The
    digest is copied as recorded at publication; it is not re-hashed here and
    is not a logical array digest.  A candidate missing any of them is refused.
    """

    attrs = tables.attrs
    if attrs.get("stage_selector_eligible") is not False:
        raise EyeAngleIOError(
            f"Eye-angle run {tables.run_name!r} is not selector-ineligible."
        )
    staging = attrs.get("cluster_output_staging")
    physical_copy = staging.get("physical_copy") if isinstance(staging, Mapping) else None
    identity = {
        "source_eye_angle_publication_owner_uuid": attrs.get(
            "atomic_publication_owner_uuid"
        ),
        "source_eye_angle_method_version": attrs.get("method_version"),
        "source_eye_angle_publication_physical_content_sha256": (
            physical_copy.get("content_sha256")
            if isinstance(physical_copy, Mapping)
            else None
        ),
    }
    missing = sorted(
        name
        for name, value in identity.items()
        if not isinstance(value, str) or not value.strip()
    )
    if missing:
        raise EyeAngleIOError(
            f"Candidate eye-angle run {tables.run_name!r} does not record "
            + ", ".join(missing)
            + "; its publication identity cannot be bound."
        )
    digest = identity["source_eye_angle_publication_physical_content_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise EyeAngleIOError(
            f"Candidate eye-angle run {tables.run_name!r} records a malformed "
            "publication content digest."
        )
    return {
        "source_eye_angle_authority_profile": (
            EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1
        ),
        "source_eye_angle_selector_eligible": False,
        **identity,
    }


def load_eye_gaze_frame_series(
    root: zarr.Group,
    *,
    eye_angle_run: str,
    eye_angle_family: str,
    frames: np.ndarray,
    allowed_families: tuple[str, ...],
    legacy_compatibility: bool = False,
    authority_profile_id: str = EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load frame-aligned gaze series for bout-level eye summaries.

    Under the selector-ineligible canary profile the returned source refs
    additionally record the profile and the candidate's lifecycle; refs read
    under the default profile keep their existing field set.
    """

    family = str(eye_angle_family).strip()
    if family not in allowed_families:
        expected = ", ".join(allowed_families)
        raise EyeAngleIOError(f"Unsupported eye_angle_family {eye_angle_family!r}; expected one of: {expected}")

    tables = load_eye_angle_run_tables(
        root,
        run_name=eye_angle_run,
        legacy_compatibility=legacy_compatibility,
        authority_profile_id=authority_profile_id,
    )
    if tables.schema_version < 2:
        raise EyeAngleIOError(
            f"Eye-angle run {tables.run_name!r} has schema_version={tables.schema_version}; "
            "bout eye-gaze summaries require schema v2 frame-level gaze arrays."
        )
    if not tables.frame:
        raise EyeAngleIOError(f"Eye-angle run {tables.run_name!r} is missing angles/frame outputs.")

    required_arrays = {
        "left_gaze_deg": "left_gaze_deg",
        "right_gaze_deg": "right_gaze_deg",
        "vergence_gaze_deg": "vergence_gaze_deg",
    }
    series: dict[str, np.ndarray] = {}
    source_arrays: dict[str, str] = {}
    for key, array_name in required_arrays.items():
        values = tables.frame.get(array_name)
        if values is None:
            raise EyeAngleIOError(f"Eye-angle run {tables.run_name!r} is missing angles/frame/{array_name}.")
        source_path = f"{tables.run_path}/angles/frame/{array_name}"
        source_path = _logical_source_path(tables, source_path)
        series[key] = aligned_frame_values(
            values,
            frames,
            dtype=np.float64,
            source_path=source_path,
        )
        source_arrays[key] = source_path

    signed_name = "vergence_gaze_signed_deg"
    signed_values = tables.frame.get(signed_name)
    if signed_values is not None:
        source_path = f"{tables.run_path}/angles/frame/{signed_name}"
        source_path = _logical_source_path(tables, source_path)
        series[signed_name] = aligned_frame_values(
            signed_values,
            frames,
            dtype=np.float64,
            source_path=source_path,
        )
        source_arrays[signed_name] = source_path
    else:
        series[signed_name] = np.full(frames.shape[0], float("nan"), dtype=np.float64)

    valid = np.isfinite(series["left_gaze_deg"]) & np.isfinite(series["right_gaze_deg"])
    valid &= np.isfinite(series["vergence_gaze_deg"])
    valid_frame = tables.qa_frame.get("valid_frame")
    if valid_frame is not None:
        source_path = f"{tables.run_path}/qa/frame/valid_frame"
        source_path = _logical_source_path(tables, source_path)
        valid &= aligned_frame_values(
            valid_frame,
            frames,
            dtype=bool,
            source_path=source_path,
        )
        source_arrays["valid_frame"] = source_path
    series["valid_frame"] = np.asarray(valid, dtype=bool)

    source_refs = {
        "source_eye_angle_run": tables.run_name,
        "source_eye_angle_path": tables.run_path,
        "source_eye_angle_schema_version": tables.schema_version,
        "source_eye_angle_family": family,
        "source_eye_angle_arrays": source_arrays,
    }
    if authority_profile_id == EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1:
        source_refs.update(_candidate_eye_angle_source_identity(tables))
    return series, source_refs


def frame_time_seconds(tables: EyeAngleRunTables, *, row_count: int) -> Optional[np.ndarray]:
    """Return frame-aligned timestamps when present and length-compatible."""

    return optional_1d_array(tables.support, "frame_time_seconds", length=row_count)


def roi_time_seconds(tables: EyeAngleRunTables, *, row_count: int) -> Optional[np.ndarray]:
    """Return ROI-aligned timestamps when present and length-compatible."""

    return optional_1d_array(tables.support, "time_seconds", length=row_count)


def roi_frame_indices(tables: EyeAngleRunTables, *, row_count: int) -> Optional[np.ndarray]:
    """Return ROI frame indices when present and length-compatible."""

    values = optional_1d_array(tables.support, "frame_indices", length=row_count)
    if values is None:
        return None
    return values.astype(np.int64, copy=False)


__all__ = [
    "EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_ELIGIBLE_V1",
    "EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1",
    "EYE_ANGLE_LAYOUT_COMPACT_DENSE_V2",
    "EYE_ANGLE_LAYOUT_HIERARCHICAL_V1",
    "EYE_ANGLE_RUN_PARENT",
    "EYE_ANGLE_ROW_COUNT_COLUMNS",
    "EYE_ANGLE_TIMESERIES_COLUMNS",
    "EyeAngleIOError",
    "EyeAngleMedianWindow",
    "EyeAngleRunOption",
    "EyeAngleRunTables",
    "EyeAngleSeriesCatalog",
    "EyeAngleSeriesWindow",
    "aligned_frame_values",
    "catalog_eye_angle_series",
    "discover_eye_angle_run_options",
    "eye_angle_median_procedure",
    "first_array_length",
    "frame_time_seconds",
    "load_eye_angle_median_rows",
    "load_eye_angle_run_tables",
    "load_eye_angle_series_rows",
    "load_eye_angle_series_window",
    "load_eye_gaze_frame_series",
    "optional_1d_array",
    "resolve_eye_angle_run",
    "resolve_completed_ineligible_eye_angle_run",
    "roi_frame_indices",
    "roi_time_seconds",
]
