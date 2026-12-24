"""Crop-quality row extractors for registry scans."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import zarr

from fisheye.shared.batch_logging import utc_now
from fisheye.shared.roi_pixel_contract import normalize_pixel_contract
from fisheye.shared.type_conversions import normalize_attr as _decode_attr
from fisheye.shared.orange_crop_compression import crop_run_source_compression
from fisheye.shared.zarr.crop_consumer import authoritative_crop_roi_pixel_contract
from fisheye.shared.zarr.training_crop_materialization import (
    SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER,
)

_LOGGER = logging.getLogger(__name__)


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except Exception:
        return None


def _as_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except Exception:
        return None


def _coerce_mapping(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (bytes, bytearray)):
        text = value.decode("utf-8", "ignore").strip()
    elif isinstance(value, str):
        text = value.strip()
    else:
        return None
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except Exception:
        return None
    if isinstance(parsed, Mapping):
        return dict(parsed)
    return None


def _canonical_json_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except TypeError:
        return json.dumps(str(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _normalize_path_text(value: Any) -> Optional[str]:
    text = _decode_attr(value)
    if not text:
        return None
    return str(text).strip().strip("/") or None


def _crop_run_names(crop_parent: zarr.Group) -> List[str]:
    names: List[str] = []
    try:
        names = list(crop_parent.group_keys())
    except Exception:
        names = [name for name in crop_parent.keys() if isinstance(name, str)]
    store_root = getattr(getattr(crop_parent, "store", None), "root", None)
    parent_path = _decode_attr(getattr(crop_parent, "path", None))
    if store_root is not None and parent_path:
        try:
            base_path = Path(store_root) / parent_path
            names.extend(
                child.name
                for child in base_path.iterdir()
                if child.is_dir() and (child / "zarr.json").is_file()
            )
        except Exception:
            pass
    return sorted({str(name) for name in names})


def _open_child_group(parent: Any, key: str) -> Any:
    store = getattr(parent, "store", None)
    if store is None:
        return None
    parent_path = _decode_attr(getattr(parent, "path", None))
    child_path = f"{parent_path}/{key}" if parent_path else key
    try:
        return zarr.open_group(store=store, path=child_path, mode="r")
    except TypeError:
        try:
            return zarr.open_group(store, mode="r", path=child_path)
        except Exception:
            return None
    except Exception:
        return None


def _get_group(parent: Any, key: str) -> Any:
    child = None
    getter = getattr(parent, "get", None)
    if callable(getter):
        try:
            child = getter(key)
        except Exception:
            child = None
    if child is not None:
        return child
    try:
        child = parent[key]
    except Exception:
        child = None
    if child is not None:
        return child
    return _open_child_group(parent, key)


def _infer_crop_storage_mode(crop_group: zarr.Group) -> Optional[str]:
    explicit = _decode_attr(crop_group.attrs.get("crop_storage_mode"))
    if explicit:
        return str(explicit)
    if "roi_images" in crop_group:
        return "materialized"
    if "roi_coordinates_full" in crop_group or "bbox_norm_coords" in crop_group:
        return "geometry_only"
    return None


_PIXEL_CONTRACT_DECLARATION_ATTRS = (
    "roi_pixel_contract",
    "crop_pixel_contract",
    "roi_pixel_contract_name",
)


def _declares_pixel_contract(crop_group: zarr.Group) -> bool:
    """Whether the run carries any pixel-contract declaration attr at all."""

    return any(
        crop_group.attrs.get(key) is not None for key in _PIXEL_CONTRACT_DECLARATION_ATTRS
    )


def _declared_crop_pixel_contract(
    crop_group: zarr.Group,
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return the pixel contract and name the run's attrs declare, as stored."""

    contract = normalize_pixel_contract(
        crop_group.attrs.get("roi_pixel_contract") or crop_group.attrs.get("crop_pixel_contract")
    )
    contract_name = _decode_attr(crop_group.attrs.get("roi_pixel_contract_name"))
    if not contract_name and contract:
        contract_name = _decode_attr(contract.get("name"))
    return contract, str(contract_name) if contract_name else None


def _hybrid_run_is_lossless(
    crop_group: zarr.Group, crop_run: str, zarr_path: Optional[Path]
) -> bool:
    """Whether an acquisition-hybrid training crop run records a lossless source.

    Uses the one compression reader.  A run whose compression is constant QP,
    not recorded, not admitted, or unreadable is not lossless.
    """

    try:
        compression = crop_run_source_compression(crop_group)
    except Exception as exc:  # noqa: BLE001 - one run must not fail the dataset.
        _LOGGER.warning(
            "crop_quality: the source compression of crop run %r in %s could not "
            "be read (%s: %s); its row is recorded with no contract name.",
            crop_run,
            zarr_path,
            type(exc).__name__,
            exc,
        )
        return False
    return compression.get("kind") == "lossless"


def _resolve_crop_pixel_contract(
    crop_group: zarr.Group,
    *,
    crop_run: str,
    zarr_path: Optional[Path] = None,
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return the pixel contract and name a ``crop_quality`` row records.

    A run carrying any pixel-contract declaration attr (``roi_pixel_contract``,
    ``crop_pixel_contract`` or ``roi_pixel_contract_name``, even one that does
    not parse) is read exactly as before and the resolver is not consulted, so
    a refresh never renames or rewrites a declared row.

    A training crop run of the acquisition-hybrid provider
    (``sampled_acquisition_crop_video_hybrid``) that declares nothing takes the
    contract ``authoritative_crop_roi_pixel_contract`` resolves from its
    evidence, with the name and the JSON both taken from that one contract.
    Lossless and admitted constant-QP runs of that provider share one contract
    name (the compression is recorded beside it on the run).  This table has
    no compression beside the name yet, so the name is recorded only for a run
    whose recorded source compression is lossless, declared or not; a
    constant-QP run stays unnamed here until the registry carries its
    compression.  When the resolver returns ``None`` the run
    stays unnamed; when it refuses the run, the run stays unnamed, the refusal
    is logged, and the dataset's other runs are still extracted.

    Undeclared runs of any other source stay unnamed, as before.  The resolver
    would name some of them too (strict crop-v2 runs bind the full-frame
    camera video, older acquisition crop-video runs bind the crop video, and
    neither branch reads the source's compression); recording those names is a
    separate registry decision.
    """

    provider = _decode_attr(crop_group.attrs.get("training_materialization_provider"))
    is_hybrid_provider = provider == SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER
    if is_hybrid_provider and not _hybrid_run_is_lossless(crop_group, crop_run, zarr_path):
        # Lossless and admitted constant-QP runs of this provider share one
        # contract name, and the compression is what tells them apart.  This
        # table has no compression beside the name yet, so only a lossless
        # run's name is recorded here, whether the run declares it or not.
        return None, None
    if _declares_pixel_contract(crop_group):
        return _declared_crop_pixel_contract(crop_group)
    if not is_hybrid_provider:
        return None, None
    try:
        resolved = authoritative_crop_roi_pixel_contract(crop_group, run_id=crop_run)
    except Exception as exc:  # noqa: BLE001 - one run's refusal must not fail the dataset.
        _LOGGER.warning(
            "crop_quality: crop run %r in %s declares no pixel contract and the "
            "pixel-contract resolver refused it (%s: %s); its row is recorded "
            "with no contract name.",
            crop_run,
            zarr_path,
            type(exc).__name__,
            exc,
        )
        return None, None
    contract = normalize_pixel_contract(resolved) if resolved is not None else None
    contract_name = _decode_attr(contract.get("name")) if contract else None
    if not contract or not contract_name:
        return None, None
    return contract, str(contract_name)


def _extract_crop_quality_rows(
    root: zarr.Group,
    *,
    zarr_path: Path,
    recording_id: Optional[str],
    zarr_use: Optional[str],
) -> List[Dict[str, Any]]:
    crop_parent = root.get("crop_runs")
    if crop_parent is None:
        return []

    try:
        zarr_mtime_ns = int(zarr_path.stat().st_mtime_ns)
    except Exception:
        zarr_mtime_ns = None
    updated_utc = utc_now()

    rows: List[Dict[str, Any]] = []
    for crop_run in _crop_run_names(crop_parent):
        crop_group = _get_group(crop_parent, crop_run)
        if crop_group is None:
            continue
        summary = _coerce_mapping(crop_group.attrs.get("summary_statistics")) or {}
        review_status = _coerce_mapping(crop_group.attrs.get("crop_review_status")) or {}

        crop_created_utc = (
            _decode_attr(crop_group.attrs.get("created_at_utc"))
            or _decode_attr(crop_group.attrs.get("started_at_utc"))
            or _decode_attr(crop_group.attrs.get("created_utc"))
            or _decode_attr(crop_group.attrs.get("timestamp_utc"))
        )
        source_detect_run = _decode_attr(crop_group.attrs.get("source_detect_run"))
        source_refined_run = _decode_attr(
            crop_group.attrs.get("source_refined_run")
            or crop_group.attrs.get("source_refined_detect_run")
        )
        detection_source_type = _decode_attr(crop_group.attrs.get("detection_source_type"))
        detection_source_path = _normalize_path_text(crop_group.attrs.get("detection_source_path"))
        crop_storage_mode = _infer_crop_storage_mode(crop_group)
        roi_pixel_contract, roi_pixel_contract_name = _resolve_crop_pixel_contract(
            crop_group,
            crop_run=str(crop_run),
            zarr_path=zarr_path,
        )
        roi_image_representation = (
            _decode_attr(crop_group.attrs.get("roi_image_representation"))
            or _decode_attr(roi_pixel_contract.get("image_representation") if roi_pixel_contract else None)
        )
        roi_pixel_contract_json = _canonical_json_text(roi_pixel_contract) if roi_pixel_contract else None
        crop_schema_id = _decode_attr(crop_group.attrs.get("schema_id"))
        source_pixels = _decode_attr(
            crop_group.attrs.get("source_pixels")
            or crop_group.attrs.get("roi_pixel_provider")
        )
        provider_record_sha256 = _decode_attr(
            crop_group.attrs.get("provider_record_sha256")
        )
        routing_policy_id = _decode_attr(
            crop_group.attrs.get("source_pixel_routing_policy")
        )
        crop_policy_id = _decode_attr(crop_group.attrs.get("crop_policy_id"))
        source_acquisition_mode = _decode_attr(
            crop_group.attrs.get("source_acquisition_mode")
        )
        source_acquisition_ledger_record_sha256 = _decode_attr(
            crop_group.attrs.get("source_acquisition_crop_ledger_record_sha256")
        )

        total_rois = _as_int(summary.get("total_rois_cropped"))
        if total_rois is None and "roi_images" in crop_group:
            total_rois = int(crop_group["roi_images"].shape[0])
        if total_rois is None and "bbox_norm_coords" in crop_group:
            total_rois = int(crop_group["bbox_norm_coords"].shape[0])

        total_frames = _as_int(summary.get("total_frames"))
        if total_frames is None and "frame_counts" in crop_group:
            total_frames = int(crop_group["frame_counts"].shape[0])

        frames_with_crops = _as_int(summary.get("frames_with_crops"))
        if frames_with_crops is None and "frame_counts" in crop_group:
            try:
                frame_counts = np.asarray(crop_group["frame_counts"][:], dtype=np.int64).reshape(-1)
                frames_with_crops = int(np.sum(frame_counts > 0))
                if total_frames is None:
                    total_frames = int(frame_counts.shape[0])
            except Exception:
                frames_with_crops = None

        percent_frames_with_crops = _as_float(summary.get("percent_frames_with_crops"))
        if (
            percent_frames_with_crops is None
            and frames_with_crops is not None
            and total_frames is not None
            and int(total_frames) > 0
        ):
            percent_frames_with_crops = float(frames_with_crops) / float(total_frames) * 100.0

        n_real = _as_int(crop_group.attrs.get("n_real_detections"))
        n_interpolated = _as_int(crop_group.attrs.get("n_interpolated_detections"))
        if (n_real is None or n_interpolated is None) and "detection_source" in crop_group:
            try:
                source_codes = np.asarray(crop_group["detection_source"][:], dtype=np.int64).reshape(-1)
                if n_real is None:
                    n_real = int(np.sum(source_codes == 0))
                if n_interpolated is None:
                    n_interpolated = int(np.sum(source_codes != 0))
                if total_rois is None:
                    total_rois = int(source_codes.shape[0])
            except Exception:
                pass
        if n_interpolated is None:
            n_interpolated = 0
        if n_real is None and total_rois is not None:
            n_real = max(int(total_rois) - int(n_interpolated), 0)
        acquisition_video_rows = _as_int(summary.get("acquisition_video_rows_reused"))
        full_frame_recovery_rows = _as_int(summary.get("supplemental_rows_materialized"))
        routing_count_complete = bool(
            total_rois is not None
            and acquisition_video_rows is not None
            and full_frame_recovery_rows is not None
            and int(acquisition_video_rows) + int(full_frame_recovery_rows)
            == int(total_rois)
        )
        crop_pixel_routing_ready = int(
            crop_schema_id == "palette.hybrid_acquisition_offline_crop_run.v3"
            and source_pixels
            == "hybrid_acquisition_crop_video_offline_supplement"
            and isinstance(provider_record_sha256, str)
            and len(provider_record_sha256) == 64
            and bool(routing_policy_id)
            and bool(crop_policy_id)
            and routing_count_complete
        )

        includes_interpolated_attr = crop_group.attrs.get("includes_interpolated")
        if includes_interpolated_attr is None:
            includes_interpolated = 1 if int(n_interpolated or 0) > 0 else 0
        else:
            includes_interpolated = 1 if bool(includes_interpolated_attr) else 0

        review_timestamp_utc = (
            _decode_attr(review_status.get("timestamp_utc"))
            or _decode_attr(review_status.get("timestamp"))
            or _decode_attr(review_status.get("reviewed_at_utc"))
            or _decode_attr(review_status.get("reviewed_at"))
        )

        rows.append(
            {
                "crop_run": str(crop_run),
                "recording_id": recording_id,
                "zarr_use": zarr_use,
                "crop_created_utc": crop_created_utc,
                "source_detect_run": source_detect_run,
                "source_refined_run": source_refined_run,
                "detection_source_type": detection_source_type,
                "detection_source_path": detection_source_path,
                "crop_storage_mode": crop_storage_mode,
                "roi_image_representation": roi_image_representation,
                "roi_pixel_contract_name": roi_pixel_contract_name,
                "roi_pixel_contract_json": roi_pixel_contract_json,
                "crop_schema_id": crop_schema_id,
                "source_pixels": source_pixels,
                "provider_record_sha256": provider_record_sha256,
                "routing_policy_id": routing_policy_id,
                "crop_policy_id": crop_policy_id,
                "source_acquisition_mode": source_acquisition_mode,
                "source_acquisition_ledger_record_sha256": (
                    source_acquisition_ledger_record_sha256
                ),
                "acquisition_video_rows": acquisition_video_rows,
                "full_frame_recovery_rows": full_frame_recovery_rows,
                "crop_pixel_routing_ready": crop_pixel_routing_ready,
                "total_rois": total_rois,
                "frames_with_crops": frames_with_crops,
                "total_frames": total_frames,
                "percent_frames_with_crops": percent_frames_with_crops,
                "includes_interpolated": includes_interpolated,
                "n_real_detections": n_real,
                "n_interpolated_detections": n_interpolated,
                "review_state": _decode_attr(review_status.get("state")),
                "review_method": _decode_attr(review_status.get("method")),
                "review_intended_use": _decode_attr(review_status.get("intended_use")),
                "review_reviewer": _decode_attr(review_status.get("reviewer")),
                "review_timestamp_utc": review_timestamp_utc,
                "review_notes": _decode_attr(review_status.get("notes")),
                "zarr_mtime_ns": zarr_mtime_ns,
                "updated_utc": updated_utc,
            }
        )

    return rows


__all__ = ["_extract_crop_quality_rows"]
