#!/usr/bin/env python3
"""Export and validate merged subject-mask-training Zarr artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import zarr

from fisheye.registry.db import Registry
from fisheye.shared.batch_logging import utc_now
from fisheye.shared.frame_flags import resolve_row_identity_arrays
from fisheye.shared.mask_store import DENSE_MASK_ENCODING_V1, MaskStore, open_mask_store
from fisheye.shared.subject_mask_chunks import refined_subject_mask_storage_chunks
from fisheye.shared.subject_mask_seed_validity import (
    SeedValidityError,
    UnnamedCropRowExclusion,
    refuse_marked_nonempty_masks,
    exclude_rows_without_named_crop_pixels,
    rows_excluded_for_unnamed_crop_pixels,
    training_row_validity,
    validity_export_rule,
)

# A source that is itself a merged training export supervises only where its
# own target_valid_channels is true.
SOURCE_TARGET_VALID_RULE = "supervised_only_where_source_target_valid_channels"
from fisheye.shared.training_zarr_helpers import (
    CROP_PIXEL_NAMING_NOT_JUDGED_KEY,
    RECORDING_RULE,
    ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY,
    SPLIT_STRATEGY_BY_RECORDING,
    SPLIT_STRATEGY_CHOICES,
    SPLIT_STRATEGY_GLOBAL_RANDOM,
    json_dict as _json_dict,
    json_list as _json_list,
    crop_pixel_naming_not_judged_record,
    make_split_indices as _make_split_indices,
    recording_of_store,
    resolve_source_dataset_id as _resolve_source_dataset_id,
    rows_left_out_record,
    split_by_recording,
    write_string_array as _write_string_array,
)
from fisheye.shared.training_export_source_digest import (
    COMPONENT_REVIEW_STATES_KEY,
    READ_MASK_STORE_DENSE,
    ROWS_ALL,
    SOURCE_RUN_DIGESTS_KEY,
    SourceRowsHasher,
    build_source_run_digests,
    component_review_states,
)
from fisheye.shared.type_conversions import normalize_attr as _as_text
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.utils.export_subject_mask_source_digests import (
    BOTH_PARTS,
    CROP_RUN_ATTR,
    LABELS,
    REVIEW_STATUSES_ATTR,
    MaskSourceReads,
    mask_source_record,
    note_dataset_id_lookup,
    note_mask_surface_choice,
)
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)

TARGET_SCHEMAS: Dict[str, Tuple[str, ...]] = {
    "subject_v1_union": ("subject_body", "eyes_union", "swim_bladder"),
    "subject_v1_lr": ("subject_body", "eye_left", "eye_right", "swim_bladder"),
}
LABEL_SCHEMA_CHOICES = ("auto", "subject_v1_union", "subject_v1_lr")
SUBJECT_STAGE_CHOICES = ("subject_mask_runs", "refined_subject_masks_runs")
LABEL_ORIGIN_CODES = {
    "unknown": 0,
    "auto": 1,
    "manual_review": 2,
    "manual_training": 3,
    "interpolated": 4,
    "synthetic": 5,
}
SUPERVISION_MODE_CODES = {
    "no_supervision": 0,
    "dense": 1,
    "explicit_negative": 2,
    "box_only": 3,
}
TRAINING_MASK_STORAGE_FORMAT = "dense_uint8"
TRAINING_MASK_STORAGE_SURFACE = "masks_roi"
EXPORT_TOOL = "fisheye.utils.export_subject_mask_training_zarr"

# The split strategies, the recording rule and ``recording_of_store`` live in
# ``fisheye.shared.training_zarr_helpers`` (one rule for every merged training
# exporter) and stay importable from here.

_utc_now = utc_now


def _clean_slug(value: Optional[str], fallback: str) -> str:
    text = _as_text(value) or fallback
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in text)
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def _collapse_source_attr(values: Sequence[str], *, mixed_value: str = "mixed") -> str:
    normalized = [str(value).strip() for value in values if str(value).strip()]
    if not normalized:
        return ""
    unique = list(dict.fromkeys(normalized))
    return unique[0] if len(unique) == 1 else mixed_value


def _normalize_input_format(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"gray", "grey", "grayscale"}:
        return "gray"
    if text in {"rgb", "color", "colour"}:
        return "rgb"
    return None


def _normalize_label_schema(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in TARGET_SCHEMAS:
        return text
    if text == "auto":
        return "auto"
    return None


def _normalize_subject_stage_group(value: Optional[str]) -> str:
    text = _as_text(value) or "subject_mask_runs"
    if text not in SUBJECT_STAGE_CHOICES:
        raise ValueError(
            f"Unsupported subject-mask source stage {text!r}. "
            f"Expected one of {sorted(SUBJECT_STAGE_CHOICES)}."
        )
    return text


def _normalize_bool_array(value: Any, *, expected_len: int) -> np.ndarray:
    if value is None:
        return np.ones((expected_len,), dtype=np.bool_)
    if isinstance(value, zarr.Array):
        arr = np.asarray(value[:], dtype=np.bool_)
    else:
        arr = np.asarray(value, dtype=np.bool_)
    arr = arr.reshape(-1)
    if int(arr.shape[0]) != int(expected_len):
        raise ValueError(
            f"available_channels length mismatch ({arr.shape[0]} != expected {expected_len})."
        )
    return arr.astype(np.bool_, copy=False)


def _normalize_mask_labels(value: Any) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [value]
    return []


def _resolve_source_run(
    root: zarr.Group,
    *,
    stage_group: str,
    run_name: Optional[str],
    reads: Optional[MaskSourceReads] = None,
    parts: Sequence[str] = (LABELS,),
) -> Tuple[str, zarr.Group]:
    """The source run: the one named, else the parent's ``latest``, else the last by name.

    ``reads``, when given, is told what chose a run that was not named: the
    parent's ``latest`` and, when the runs were listed, their names.
    """

    parent = root.get(stage_group)
    if not isinstance(parent, zarr.Group):
        raise ValueError(f"Missing required group '{stage_group}'.")
    if run_name:
        if run_name not in parent:
            raise ValueError(f"Subject-mask run '{run_name}' not found under {stage_group}.")
        return str(run_name), parent[str(run_name)]
    latest = _as_text(parent.attrs.get("latest"))
    if reads is not None:
        reads.note_attributes(stage_group, parent.attrs, ("latest",), parts=parts)
    if latest and latest in parent:
        return latest, parent[latest]
    names = (
        sorted(str(name) for name in parent.group_keys())
        if hasattr(parent, "group_keys")
        else sorted(parent.keys())
    )
    if reads is not None and hasattr(parent, "group_keys"):
        reads.note_members(stage_group, names, parts=parts)
    if not names:
        raise ValueError(f"No subject-mask runs found under {stage_group}.")
    return str(names[-1]), parent[str(names[-1])]


def _resolve_crop_run(
    root: zarr.Group,
    *,
    requested: Optional[str],
    source_group: zarr.Group,
    reads: Optional[MaskSourceReads] = None,
) -> Tuple[str, zarr.Group]:
    """The crop run: the one requested, else the mask run's own, else ``latest``, else the last by name.

    ``reads``, when given, is told what chose a crop run that was not
    requested, in both parts: the crop run decides the images and the boxes.
    """

    crop_name = _as_text(requested) or _as_text(source_group.attrs.get("source_crop_run"))
    if reads is not None and _as_text(requested) is None:
        reads.note_attributes(source_group.path, source_group.attrs, (CROP_RUN_ATTR,), parts=BOTH_PARTS)
    crop_parent = root.get("crop_runs")
    if not isinstance(crop_parent, zarr.Group):
        raise ValueError("Missing required group 'crop_runs'.")
    if crop_name is None:
        latest = _as_text(crop_parent.attrs.get("latest"))
        if reads is not None:
            reads.note_attributes("crop_runs", crop_parent.attrs, ("latest",), parts=BOTH_PARTS)
        if latest and latest in crop_parent:
            crop_name = latest
    if crop_name is None:
        names = (
            sorted(str(name) for name in crop_parent.group_keys())
            if hasattr(crop_parent, "group_keys")
            else sorted(crop_parent.keys())
        )
        if reads is not None and hasattr(crop_parent, "group_keys"):
            reads.note_members("crop_runs", names, parts=BOTH_PARTS)
        if not names:
            raise ValueError("No crop runs found under crop_runs.")
        crop_name = str(names[-1])
    if crop_name not in crop_parent:
        raise ValueError(f"Crop run '{crop_name}' not found under crop_runs.")
    return str(crop_name), crop_parent[str(crop_name)]


def _resolve_source_schema(
    source_group: zarr.Group, *, stage_group: str, reads: Optional[MaskSourceReads] = None
) -> Tuple[str, List[str], np.ndarray]:
    """The run's schema, labels and channel availability (every channel when it stores none).

    ``reads``, when given, is told the two attributes read and
    ``available_channels`` as stored, or that it is absent.
    """

    if reads is not None:
        reads.note_attributes(source_group.path, source_group.attrs, ("label_schema_id", "mask_labels"))
    label_schema_id = _as_text(source_group.attrs.get("label_schema_id"))
    if label_schema_id not in TARGET_SCHEMAS:
        raise ValueError(
            f"Unsupported subject-mask source schema {label_schema_id!r}. Expected one of {sorted(TARGET_SCHEMAS)}."
        )
    mask_labels = _normalize_mask_labels(source_group.attrs.get("mask_labels"))
    expected = list(TARGET_SCHEMAS[label_schema_id])
    if mask_labels != expected:
        raise ValueError(
            f"{stage_group} mask_labels mismatch for schema {label_schema_id}: "
            f"{mask_labels!r} != {expected!r}."
        )
    stored_available = source_group.get("available_channels")
    if reads is not None:
        if stored_available is None:
            reads.note_absent(f"{source_group.path}/available_channels")
        elif isinstance(stored_available, zarr.Array):
            # Read once: the values noted are the values used.
            stored_available = reads.take(f"{source_group.path}/available_channels", stored_available[:])
    available = _normalize_bool_array(
        stored_available,
        expected_len=len(expected),
    )
    return label_schema_id, expected, available


def _resolve_target_schema(requested: str, *, source_schema_ids: Sequence[str]) -> str:
    if requested != "auto":
        if requested == "subject_v1_lr" and any(schema != "subject_v1_lr" for schema in source_schema_ids):
            raise ValueError(
                "subject_v1_lr export requires all source runs to already provide subject_v1_lr labels."
            )
        return requested
    if source_schema_ids and all(schema == "subject_v1_lr" for schema in source_schema_ids):
        return "subject_v1_lr"
    return "subject_v1_union"


def _infer_input_format(roi_images: zarr.Array, requested: Optional[str]) -> str:
    explicit = _normalize_input_format(requested)
    if explicit:
        return explicit
    if int(roi_images.ndim) == 4 and int(roi_images.shape[-1]) == 3:
        return "rgb"
    return "gray"


def _projection_mode(source_schema_id: str, target_schema_id: str) -> str:
    if source_schema_id == target_schema_id:
        return "schema_identity"
    if source_schema_id == "subject_v1_lr" and target_schema_id == "subject_v1_union":
        return "eyes_union_from_subject_lr"
    raise ValueError(
        f"Unsupported source/target schema projection: {source_schema_id} -> {target_schema_id}."
    )


def _session_id_for_export(out_zarr: Path, *, training_set_id: Optional[str]) -> str:
    base = training_set_id or out_zarr.stem
    slug = _clean_slug(base, fallback="subject_masks_training")
    return slug if slug.endswith("_merged") else f"{slug}_merged"


def _copy_optional_array(
    src_group: zarr.Group,
    name: str,
    *,
    fallback_name: Optional[str] = None,
    default: Optional[np.ndarray] = None,
    reads: Optional[MaskSourceReads] = None,
) -> np.ndarray:
    """``reads``, when given, is told each array read, as stored, and each name looked for and absent."""

    if name in src_group:
        stored = np.asarray(src_group[name][:])
        if reads is not None:
            reads.note_array(f"{src_group.path}/{name}", stored)
        return stored
    if reads is not None:
        reads.note_absent(f"{src_group.path}/{name}")
    if fallback_name and fallback_name in src_group:
        stored = np.asarray(src_group[fallback_name][:])
        if reads is not None:
            reads.note_array(f"{src_group.path}/{fallback_name}", stored)
        return stored
    if fallback_name and reads is not None:
        reads.note_absent(f"{src_group.path}/{fallback_name}")
    if default is not None:
        return default
    raise ValueError(f"Missing required array '{name}'.")


def _codebook_attr(codebook: Dict[str, int]) -> Dict[str, int]:
    return {str(name): int(code) for name, code in codebook.items()}


def _normalize_codebook_attr(value: Any) -> Optional[Dict[str, int]]:
    if not isinstance(value, Mapping):
        return None
    normalized: Dict[str, int] = {}
    for key, raw_code in value.items():
        try:
            normalized[str(key)] = int(raw_code)
        except (TypeError, ValueError):
            return None
    return normalized


@dataclass(frozen=True)
class SubjectMergeSourceSpec:
    source_zarr: Path
    subject_run: Optional[str] = None
    crop_run: Optional[str] = None
    stage_group: str = "subject_mask_runs"
    allow_unapproved_refined: bool = False


@dataclass(frozen=True)
class SubjectResolvedSource:
    source_zarr: Path
    dataset_id: str
    stage_group: str
    subject_run: str
    crop_run: str
    source_schema_id: str
    source_mask_labels: Tuple[str, ...]
    available_channels: np.ndarray
    projection_mode: str
    roi_images: zarr.Array
    bbox_norm_coords: zarr.Array
    crop_bbox_norm_coords: zarr.Array
    frame_indices: np.ndarray
    source_refined_row_ids: np.ndarray
    source_detect_row_index: np.ndarray
    detection_source: np.ndarray
    mask_store: MaskStore
    mask_shape_hw: Tuple[int, int]
    mask_store_encoding: str
    mask_store_surface: str
    row_count: int
    input_format: str
    # Per row and source channel, whether it may be supervised: only for a
    # mask seed or an editable run made from one; None means every row.
    row_valid: Optional[np.ndarray] = None
    # What ``row_valid`` comes from (seed validity, the source's own
    # target_valid_channels, or both); None when row_valid is None.
    row_valid_rule: Optional[str] = None
    # Rows and source channels a person marked absent (checked empty); None without any mark.
    marked_absent: Optional[np.ndarray] = None
    # What this export read from the source while resolving it; the copy adds
    # its reads, and the whole goes into training_export.source_run_digests.
    # None when the source is resolved for another purpose (a comparison).
    source_reads: Optional[MaskSourceReads] = None
    # Whether the approval gate ran, and the review states at that time.
    approval_gate_applied: bool = False
    component_review_states: Optional[Dict[str, str]] = None
    # The stored rows exported, in order, when rows are left out because their
    # crop pixels have no named format (``rows_left_out``); None means every
    # stored row. ``row_count`` and the per-row arrays above then hold the
    # exported rows only; the mask store and the crop arrays still hold every
    # stored row.
    source_rows: Optional[np.ndarray] = None
    # The exclusion those rows come from; None when no row is left out.
    rows_left_out: Optional[UnnamedCropRowExclusion] = None
    # Set when the crop pixel reader refused a crop run that cannot be named by
    # row: it can have no row without a named format, its naming is "not judged"
    # and every row is exported. The exclusion, whose ``not_judged_reason`` is the
    # reader's text. None otherwise.
    pixel_naming_not_judged: Optional[UnnamedCropRowExclusion] = None


def _exported_rows(source: Any) -> List[int]:
    """The stored rows of a source that are exported, in export order."""

    if source.source_rows is None:
        return list(range(int(source.row_count)))
    return [int(row) for row in source.source_rows]


def _rows_left_after_exclusion(
    exclusion: UnnamedCropRowExclusion, *, rows: int, label: str
) -> Optional[np.ndarray]:
    """The stored rows a source exports once ``exclusion``'s rows are left out; None when it leaves none out.

    The export pairs mask row ``i`` with crop row ``i``, so the rows the
    exclusion names for the mask run must be the crop run's own excluded
    rows. A run whose ``source_crop_row_ids`` pair its rows otherwise is
    refused when its crop run excludes rows: the pixels written for a row
    would not be the ones the exclusion judged.
    """

    if not exclusion.resolved:
        raise ValueError(
            f"{label}: the rows without named crop pixels cannot be told ({exclusion.not_resolved_reason})."
        )
    if not int(exclusion.excluded_row_count):
        return None
    excluded = np.asarray(exclusion.excluded_rows, dtype=np.bool_)
    by_crop_row = exclusion.crop_excluded_rows
    if excluded.shape != (int(rows),) or by_crop_row is None or not np.array_equal(excluded, by_crop_row):
        raise ValueError(
            f"{label}: its crop run {exclusion.crop_run!r} leaves rows out because their pixels have no named "
            "format, and the run's rows are not that crop run's rows in order (source_crop_row_ids), so the "
            "rows to leave out of the export cannot be matched to the crop images it copies."
        )
    return np.flatnonzero(~excluded).astype(np.int64)


def _resolve_source_spec(
    spec: SubjectMergeSourceSpec,
    *,
    registry_path: Optional[Path],
    target_schema_id: str,
    requested_input_format: Optional[str],
    allow_unapproved_refined: bool = False,
    record_reads: bool = False,
) -> SubjectResolvedSource:
    """Resolve one source as the export reads it.

    ``record_reads`` starts the source's read log
    (``SubjectResolvedSource.source_reads``) for
    ``training_export.source_run_digests``: every array read here, as stored;
    every path looked for and not found; every attribute that decides what is
    exported. It adds no read of array data and changes no result.

    Rows whose crop pixels have no named format, in a crop run that names its
    rows one by one, are left out (maintainer decision 2026-12-24): the
    result's ``row_count`` and per-row arrays hold the exported rows,
    ``source_rows`` says which stored rows they are, and ``rows_left_out``
    is the exclusion. A source without such a row resolves as before.
    """

    source_path = Path(spec.source_zarr).expanduser().resolve()
    root = zarr.open_group(str(source_path), mode="r", use_consolidated=False)
    reads = MaskSourceReads(source_path, root) if record_reads else None
    stage_group = _normalize_subject_stage_group(spec.stage_group)
    subject_run, subject_group = _resolve_source_run(
        root,
        stage_group=stage_group,
        run_name=spec.subject_run,
        reads=reads,
        # A mask run that was not named decides the images too, unless the crop run was requested.
        parts=BOTH_PARTS if _as_text(spec.crop_run) is None else (LABELS,),
    )
    run_path = f"{stage_group}/{subject_run}"
    crop_run, crop_group = _resolve_crop_run(
        root, requested=spec.crop_run, source_group=subject_group, reads=reads
    )
    crop_path = f"crop_runs/{crop_run}"

    if "roi_images" not in crop_group:
        raise ValueError(f"{source_path.name}: crop_runs/{crop_run} missing roi_images.")
    if "bbox_norm_coords" not in crop_group:
        raise ValueError(f"{source_path.name}: crop_runs/{crop_run} missing bbox_norm_coords.")
    source_schema_id, source_labels, available_channels = _resolve_source_schema(
        subject_group,
        stage_group=stage_group,
        reads=reads,
    )
    mask_store = open_mask_store(
        subject_group,
        source_path=f"{source_path}/{stage_group}/{subject_run}",
        prefer="dense",
    )
    if reads is not None:
        note_mask_surface_choice(reads, run_path, subject_group, str(mask_store.storage_surface))
    if tuple(mask_store.mask_labels) != tuple(source_labels):
        raise ValueError(
            f"{source_path.name}: {stage_group}/{subject_run} mask store labels mismatch: "
            f"{list(mask_store.mask_labels)!r} != {source_labels!r}."
        )
    approval_gate_applied = stage_group == "refined_subject_masks_runs" and not (
        bool(allow_unapproved_refined) or bool(spec.allow_unapproved_refined)
    )
    if approval_gate_applied:
        _require_approved_refined_subject_components(
            subject_group,
            source_zarr=source_path,
            run_name=subject_run,
            mask_labels=source_labels,
            available_channels=available_channels,
            reads=reads,
        )
    projection_mode = _projection_mode(source_schema_id, target_schema_id)
    try:
        written_valid = training_row_validity(
            subject_group,
            stage_group=stage_group,
            mask_labels=source_labels,
            rows=int(mask_store.n_rows),
            label=f"{source_path.name}: {stage_group}/{subject_run}",
            reads=reads.view(prefix=run_path) if reads is not None else None,
            exclude_unnamed_crop_rows=False,  # applied on the next line
        )
        # Rows that the crop run whose pixels are exported excludes for unnamed pixels
        # are never supervised: here they are left out of the export altogether
        # (below), so the rows that remain keep the validity that was written.
        # What the exclusion reads of the crop run decides which label rows and
        # which image rows are exported: it is noted in both parts.
        row_validity = exclude_rows_without_named_crop_pixels(
            written_valid, subject_group, stage_group=stage_group, mask_labels=source_labels,
            rows=int(mask_store.n_rows), label=f"{source_path.name}: {stage_group}/{subject_run}",
            reads=reads.view(prefix=run_path) if reads is not None else None,
            store_reads=reads.view(parts=BOTH_PARTS) if reads is not None else None,
            crop_group=crop_group, crop_run=crop_run,
        )
        row_valid = row_validity.written
        # A marked cell with pixels is neither a part nor an absent: refused, seeded or not.
        # The marks are noted here for every refined source, with or without seed
        # validity; the masks of marked cells it reads are read again by the copy,
        # which is the read that is digested.
        marked_absent = refuse_marked_nonempty_masks(
            subject_group, stage_group=stage_group, mask_labels=source_labels, rows=int(mask_store.n_rows),
            label=f"{source_path.name}: {stage_group}/{subject_run}",
            read_masks=lambda rows, channel: mask_store.read_dense(rows=rows, channels=[channel]),
            reads=reads.view(prefix=run_path) if reads is not None else None,
        )
    except SeedValidityError as exc:
        raise ValueError(str(exc)) from exc
    # The rule of the rows exported. The rows the crop run excludes are not among
    # them, so the rule carries no exclusion: that is recorded once, per source,
    # in training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY].
    seed_rule = validity_export_rule(marked_absent)
    row_valid_rule = seed_rule if row_valid is not None else None
    has_target_valid = "target_valid_channels" in subject_group
    if reads is not None and not has_target_valid:
        reads.note_absent(f"{run_path}/target_valid_channels")
    if has_target_valid:
        # A merged training export used as a source (review finding N2): its rows
        # are supervised only where it said so; its empty unsupervised rows must
        # not become supervised absents in the re-export.
        stored_target_valid = np.asarray(subject_group["target_valid_channels"][:])
        if reads is not None:
            reads.note_array(f"{run_path}/target_valid_channels", stored_target_valid)
        source_target_valid = np.asarray(stored_target_valid, dtype=np.bool_)
        if source_target_valid.shape != (int(mask_store.n_rows), len(source_labels)):
            raise ValueError(
                f"{source_path.name}: {stage_group}/{subject_run}/target_valid_channels has shape "
                f"{tuple(source_target_valid.shape)}, not {(int(mask_store.n_rows), len(source_labels))}."
            )
        if row_valid is None:
            row_valid, row_valid_rule = source_target_valid, SOURCE_TARGET_VALID_RULE
        else:
            row_valid = np.asarray(row_valid, dtype=np.bool_) & source_target_valid
            row_valid_rule = f"{seed_rule}+{SOURCE_TARGET_VALID_RULE}"
    roi_images = crop_group["roi_images"]
    if int(roi_images.shape[0]) != int(mask_store.n_rows):
        raise ValueError(
            f"{source_path.name}: row mismatch between crop_runs/{crop_run}/roi_images "
            f"({roi_images.shape[0]}) and {stage_group}/{subject_run} masks ({mask_store.n_rows})."
        )
    bbox_norm = crop_group["bbox_norm_coords"]
    crop_bbox = crop_group["crop_bbox_norm_coords"] if "crop_bbox_norm_coords" in crop_group else bbox_norm
    if reads is not None and crop_bbox is bbox_norm:
        reads.note_absent(f"{crop_path}/crop_bbox_norm_coords")
    frame_indices = _copy_optional_array(
        crop_group,
        "frame_indices",
        default=np.arange(int(roi_images.shape[0]), dtype=np.int64),
        reads=reads,
    ).astype(np.int64, copy=False)
    detection_source = _copy_optional_array(
        crop_group,
        "detection_source",
        default=np.zeros((int(roi_images.shape[0]),), dtype=np.int8),
        reads=reads,
    ).astype(np.int8, copy=False)
    source_refined_row_ids, source_detect_row_index = resolve_row_identity_arrays(
        subject_group,
        crop_group,
        total_rois=int(roi_images.shape[0]),
        reads=reads.view(prefix=run_path) if reads is not None else None,
        fallback_reads=reads.view(prefix=crop_path) if reads is not None else None,
    )

    dataset_id = _resolve_source_dataset_id(
        source_root=root,
        source_path=source_path,
        registry_path=registry_path,
    )
    if reads is not None:
        note_dataset_id_lookup(reads, root)
    input_format = _infer_input_format(roi_images, requested_input_format)
    row_count = int(mask_store.n_rows)
    source_rows = _rows_left_after_exclusion(
        row_validity.exclusion, rows=row_count, label=f"{source_path.name}: {stage_group}/{subject_run}"
    )
    if source_rows is not None:
        row_count = int(source_rows.shape[0])
        frame_indices = frame_indices[source_rows]
        detection_source = detection_source[source_rows]
        source_refined_row_ids = np.asarray(source_refined_row_ids)[source_rows]
        source_detect_row_index = np.asarray(source_detect_row_index)[source_rows]
        if row_valid is not None:
            row_valid = np.asarray(row_valid)[source_rows]
        if marked_absent is not None:
            marked_absent = np.asarray(marked_absent)[source_rows]
    return SubjectResolvedSource(
        source_zarr=source_path,
        dataset_id=dataset_id,
        stage_group=stage_group,
        subject_run=subject_run,
        crop_run=crop_run,
        source_schema_id=source_schema_id,
        source_mask_labels=tuple(source_labels),
        available_channels=available_channels.astype(np.bool_, copy=False),
        projection_mode=projection_mode,
        roi_images=roi_images,
        bbox_norm_coords=bbox_norm,
        crop_bbox_norm_coords=crop_bbox,
        frame_indices=frame_indices,
        source_refined_row_ids=source_refined_row_ids,
        source_detect_row_index=source_detect_row_index,
        detection_source=detection_source,
        mask_store=mask_store,
        mask_shape_hw=mask_store.shape_hw,
        mask_store_encoding=str(mask_store.encoding),
        mask_store_surface=str(mask_store.storage_surface),
        row_count=row_count,
        input_format=input_format,
        row_valid=row_valid,
        row_valid_rule=row_valid_rule,
        marked_absent=marked_absent,
        source_reads=reads,
        approval_gate_applied=bool(approval_gate_applied),
        component_review_states=(
            component_review_states(subject_group, source_labels) if reads is not None else None
        ),
        source_rows=source_rows,
        rows_left_out=row_validity.exclusion if source_rows is not None else None,
        pixel_naming_not_judged=(
            row_validity.exclusion if row_validity.exclusion.not_judged_reason is not None else None
        ),
    )


def _schema_label_index(label_schema_id: str) -> Dict[str, int]:
    return {label: idx for idx, label in enumerate(TARGET_SCHEMAS[label_schema_id])}


def _review_state(payload: object) -> str:
    if not isinstance(payload, Mapping):
        return ""
    return str(payload.get("state") or "").strip().lower()


def _require_approved_refined_subject_components(
    subject_group: zarr.Group,
    *,
    source_zarr: Path,
    run_name: str,
    mask_labels: Sequence[str],
    available_channels: np.ndarray,
    reads: Optional[MaskSourceReads] = None,
) -> None:
    """Refuse unless every available component is approved.

    ``reads``, when given, is told the attribute the gate reads, as read: a
    review state that changes after the export changes what a re-export does.
    """

    if reads is not None:
        reads.note_attributes(subject_group.path, subject_group.attrs, (REVIEW_STATUSES_ATTR,))
    reviews = subject_group.attrs.get("component_review_statuses")
    if not isinstance(reviews, Mapping):
        reviews = {}
    for index, component_name in enumerate(mask_labels):
        if index >= int(available_channels.shape[0]) or not bool(available_channels[index]):
            continue
        state = _review_state(reviews.get(component_name))
        if state != "approved":
            display_state = state or "missing"
            raise ValueError(
                f"{source_zarr.name}: refined_subject_masks_runs/{run_name} component "
                f"{component_name!r} is not approved for training export "
                f"(review state: {display_state}). Pass allow_unapproved_refined=True "
                "or --allow-unapproved-refined for draft/QA export."
            )


def _project_masks_and_validity(
    source_masks: np.ndarray,
    *,
    source_schema_id: str,
    source_available: np.ndarray,
    target_schema_id: str,
    source_row_valid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project masks to the target schema; validity is channel availability per row.

    ``source_row_valid`` ``(rows, source channels)`` further restricts validity
    row by row (a mask seed's ``seed_valid``, or ``seed_valid | edit_applied |
    marked_absent`` for an editable run made from one). Without it every row of an available
    channel is valid, as before.
    """

    total_rows = int(source_masks.shape[0])
    if source_row_valid is not None:
        row_valid = np.asarray(source_row_valid, dtype=np.bool_)
        if row_valid.shape != (total_rows, int(source_masks.shape[1])):
            raise ValueError(
                f"row validity shape {tuple(row_valid.shape)} != {(total_rows, int(source_masks.shape[1]))}."
            )
    else:
        row_valid = None

    def rows_valid(s_idx: int) -> Any:
        return True if row_valid is None else row_valid[:, s_idx]

    height = int(source_masks.shape[2])
    width = int(source_masks.shape[3])
    target_labels = TARGET_SCHEMAS[target_schema_id]
    target_masks = np.zeros((total_rows, len(target_labels), height, width), dtype=np.uint8)
    target_valid = np.zeros((total_rows, len(target_labels)), dtype=np.bool_)

    source_idx = _schema_label_index(source_schema_id)
    target_idx = _schema_label_index(target_schema_id)

    if source_schema_id == target_schema_id:
        for label in target_labels:
            s_idx = source_idx[label]
            t_idx = target_idx[label]
            target_masks[:, t_idx] = source_masks[:, s_idx].astype(np.uint8, copy=False)
            if bool(source_available[s_idx]):
                target_valid[:, t_idx] = rows_valid(s_idx)
        return target_masks, target_valid

    if source_schema_id == "subject_v1_lr" and target_schema_id == "subject_v1_union":
        body_src = source_idx["subject_body"]
        left_src = source_idx["eye_left"]
        right_src = source_idx["eye_right"]
        bladder_src = source_idx["swim_bladder"]

        target_masks[:, target_idx["subject_body"]] = source_masks[:, body_src].astype(np.uint8, copy=False)
        target_masks[:, target_idx["eyes_union"]] = np.maximum(
            source_masks[:, left_src],
            source_masks[:, right_src],
        ).astype(np.uint8, copy=False)
        target_masks[:, target_idx["swim_bladder"]] = source_masks[:, bladder_src].astype(np.uint8, copy=False)

        if bool(source_available[body_src]):
            target_valid[:, target_idx["subject_body"]] = rows_valid(body_src)
        if bool(source_available[left_src]) and bool(source_available[right_src]):
            # The union is supervised only where both eyes are.
            target_valid[:, target_idx["eyes_union"]] = np.logical_and(
                rows_valid(left_src), rows_valid(right_src)
            )
        if bool(source_available[bladder_src]):
            target_valid[:, target_idx["swim_bladder"]] = rows_valid(bladder_src)
        return target_masks, target_valid

    raise ValueError(f"Unsupported source/target schema projection: {source_schema_id} -> {target_schema_id}.")


def _summarize_channel_supervision(
    *,
    masks_roi: np.ndarray,
    target_valid_channels: np.ndarray,
    mask_labels: Sequence[str],
) -> Dict[str, Any]:
    supervised_row_counts: Dict[str, int] = {}
    positive_row_counts: Dict[str, int] = {}
    negative_row_counts: Dict[str, int] = {}
    unsupervised_row_counts: Dict[str, int] = {}
    available_labels: List[str] = []
    missing_labels: List[str] = []

    eye_labels = {"eyes_union", "eye_left", "eye_right"}
    for idx, label in enumerate(mask_labels):
        valid_mask = np.asarray(target_valid_channels[:, idx], dtype=np.bool_)
        positive_mask = np.sum(np.asarray(masks_roi[:, idx], dtype=np.uint8), axis=(1, 2)) > 0
        supervised_count = int(np.sum(valid_mask))
        positive_count = int(np.sum(valid_mask & positive_mask))
        supervised_row_counts[str(label)] = supervised_count
        positive_row_counts[str(label)] = positive_count
        negative_row_counts[str(label)] = int(supervised_count - positive_count)
        unsupervised_row_counts[str(label)] = int(target_valid_channels.shape[0] - supervised_count)
        if supervised_count > 0:
            available_labels.append(str(label))
        else:
            missing_labels.append(str(label))

    eye_supervised = any(supervised_row_counts.get(label, 0) > 0 for label in eye_labels)
    body_supervised = supervised_row_counts.get("subject_body", 0) > 0
    bladder_supervised = supervised_row_counts.get("swim_bladder", 0) > 0
    if eye_supervised and not body_supervised and not bladder_supervised:
        coverage_class = "eyes_only"
    elif all(count > 0 for count in supervised_row_counts.values()):
        coverage_class = "dense_all_components"
    else:
        coverage_class = "partial_subject_masks"

    return {
        "coverage_class": coverage_class,
        "contains_only_eye_masks": bool(coverage_class == "eyes_only"),
        "available_labels": available_labels,
        "missing_labels": missing_labels,
        "supervised_row_counts": supervised_row_counts,
        "positive_row_counts": positive_row_counts,
        "negative_row_counts": negative_row_counts,
        "unsupervised_row_counts": unsupervised_row_counts,
    }


def _empty_supervision_count_arrays(channel_count: int) -> Dict[str, np.ndarray]:
    return {
        "supervised": np.zeros((channel_count,), dtype=np.int64),
        "positive": np.zeros((channel_count,), dtype=np.int64),
    }


def _update_supervision_count_arrays(
    counts: Dict[str, np.ndarray],
    *,
    masks_roi: np.ndarray,
    target_valid_channels: np.ndarray,
) -> None:
    masks = np.asarray(masks_roi, dtype=np.uint8)
    valid = np.asarray(target_valid_channels, dtype=np.bool_)
    for idx in range(int(valid.shape[1])):
        valid_mask = valid[:, idx]
        positive_mask = np.sum(masks[:, idx], axis=(1, 2)) > 0
        counts["supervised"][idx] += int(np.sum(valid_mask))
        counts["positive"][idx] += int(np.sum(valid_mask & positive_mask))


def _summarize_channel_supervision_from_counts(
    *,
    counts: Dict[str, np.ndarray],
    total_rows: int,
    mask_labels: Sequence[str],
) -> Dict[str, Any]:
    supervised_row_counts: Dict[str, int] = {}
    positive_row_counts: Dict[str, int] = {}
    negative_row_counts: Dict[str, int] = {}
    unsupervised_row_counts: Dict[str, int] = {}
    available_labels: List[str] = []
    missing_labels: List[str] = []

    eye_labels = {"eyes_union", "eye_left", "eye_right"}
    for idx, label in enumerate(mask_labels):
        supervised_count = int(counts["supervised"][idx])
        positive_count = int(counts["positive"][idx])
        supervised_row_counts[str(label)] = supervised_count
        positive_row_counts[str(label)] = positive_count
        negative_row_counts[str(label)] = int(supervised_count - positive_count)
        unsupervised_row_counts[str(label)] = int(total_rows - supervised_count)
        if supervised_count > 0:
            available_labels.append(str(label))
        else:
            missing_labels.append(str(label))

    eye_supervised = any(supervised_row_counts.get(label, 0) > 0 for label in eye_labels)
    body_supervised = supervised_row_counts.get("subject_body", 0) > 0
    bladder_supervised = supervised_row_counts.get("swim_bladder", 0) > 0
    if eye_supervised and not body_supervised and not bladder_supervised:
        coverage_class = "eyes_only"
    elif all(count > 0 for count in supervised_row_counts.values()):
        coverage_class = "dense_all_components"
    else:
        coverage_class = "partial_subject_masks"

    return {
        "coverage_class": coverage_class,
        "contains_only_eye_masks": bool(coverage_class == "eyes_only"),
        "available_labels": available_labels,
        "missing_labels": missing_labels,
        "supervised_row_counts": supervised_row_counts,
        "positive_row_counts": positive_row_counts,
        "negative_row_counts": negative_row_counts,
        "unsupervised_row_counts": unsupervised_row_counts,
    }


def _merge_invocation_summary(
    existing: Optional[Dict[str, Any]],
    *,
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    payload = dict(existing or {})
    payload["task_type"] = "subject_masks"
    payload["task"] = "subject_masks"
    payload["subject_mask_training_summary"] = summary
    return payload


def _register_merged_dataset_in_registry(
    *,
    registry_path: Path,
    merged_zarr: Path,
    source_zarr_paths: Sequence[Path],
    set_id: Optional[str],
    set_name: Optional[str],
    training_summary: Dict[str, Any],
    registered_source_dataset_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    registry = Registry(registry_path)
    try:
        merged_dataset_id = registry.scan_zarr(merged_zarr)
        if not merged_dataset_id:
            raise RuntimeError(f"Failed to register merged zarr: {merged_zarr}")

        source_dataset_ids: List[str] = []
        if registered_source_dataset_ids is not None:
            # --record-source-selection: the sources' registered ids, looked up read-only; no rescan.
            source_dataset_ids = [str(item) for item in registered_source_dataset_ids]
        else:
            for source_path in source_zarr_paths:
                source_dataset_id = registry.scan_zarr(source_path)
                if source_dataset_id:
                    source_dataset_ids.append(str(source_dataset_id))
        source_dataset_ids = sorted(set(source_dataset_ids))

        training_set_linked = False
        if set_id:
            existing = registry.conn.execute(
                "SELECT name, query_filter, dataset_ids_json, invocation_json FROM training_sets WHERE set_id = ?",
                (str(set_id),),
            ).fetchone()
            existing_ids = _json_list(existing["dataset_ids_json"]) if existing else []
            existing_query_filter = _json_dict(existing["query_filter"]) if existing else None
            existing_invocation = _json_dict(existing["invocation_json"]) if existing else None
            merged_ids = sorted(
                {
                    str(merged_dataset_id),
                    *(str(item) for item in source_dataset_ids if item),
                    *(str(item) for item in existing_ids if item),
                }
            )
            registry.upsert_training_set(
                set_id=str(set_id),
                name=set_name or (existing["name"] if existing else None),
                task_type="subject_masks",
                query_filter=existing_query_filter,
                dataset_ids=merged_ids,
                invocation=_merge_invocation_summary(existing_invocation, summary=training_summary),
            )
            training_set_linked = True

        registry.replace_dataset_lineage(
            child_dataset_id=str(merged_dataset_id),
            parent_dataset_ids=source_dataset_ids,
            relationship_type="training_merge_source",
            source_set_id=str(set_id) if set_id else None,
            metadata={"producer": "export_subject_mask_training_zarr"},
        )

        return {
            "registry_path": str(registry_path),
            "merged_dataset_id": str(merged_dataset_id),
            "source_dataset_ids": source_dataset_ids,
            "training_set_linked": bool(training_set_linked),
            "training_set_id": str(set_id) if set_id else None,
        }
    finally:
        registry.close()


def _split_by_recording(
    sources: Sequence[SubjectResolvedSource],
    *,
    test_recordings: Sequence[str],
    val_recordings: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], List[str]]:
    """Rows of every source go to the split its recording was named for; train otherwise."""

    return split_by_recording(
        [(source.source_zarr, int(source.row_count)) for source in sources],
        test_recordings=test_recordings,
        val_recordings=val_recordings,
    )


def _require_selection_rows_align(source: SubjectResolvedSource) -> None:
    """A recorded selection must describe the rows the export copied, image for image.

    The export pairs mask row ``i`` with crop row ``i``; the selection digest
    hashes the crop images at the run's ``source_crop_row_ids``. They agree
    only when those ids are ``0..N-1`` and the frame indices match. Rows left
    out for their crop pixels are outside the selection and outside the
    export alike, so the same holds of the rows that remain.
    """

    root = zarr.open_group(str(source.source_zarr), mode="r", use_consolidated=False)
    group = root[source.stage_group][source.subject_run]
    label = f"{source.source_zarr.name}: {source.stage_group}/{source.subject_run}"
    # The source's read log is told what is read here: each decides whether this export is made.
    reads = source.source_reads
    run_path = f"{source.stage_group}/{source.subject_run}"
    own_crop_run = _resolve_crop_run(root, requested=None, source_group=group, reads=reads)[0]
    if source.crop_run != own_crop_run:
        raise ValueError(f"{label}: the export reads crop run {source.crop_run!r} but the run's own crop run, "
                         f"which the selection digest covers, is {own_crop_run!r}.")
    if "source_crop_row_ids" not in group or "frame_indices" not in group:
        raise ValueError(f"{label} has no source_crop_row_ids/frame_indices; its selection cannot be recorded.")
    stored_crop_rows = np.asarray(group["source_crop_row_ids"][:])
    if reads is not None:
        reads.note_array(f"{run_path}/source_crop_row_ids", stored_crop_rows)
    crop_rows = np.asarray(stored_crop_rows, dtype=np.int64).reshape(-1)
    if not np.array_equal(crop_rows, np.arange(int(source.mask_store.n_rows), dtype=np.int64)):
        raise ValueError(f"{label}: source_crop_row_ids are not 0..N-1, so exported rows are not the crop rows "
                         "the selection digest covers.")
    stored_frames = np.asarray(group["frame_indices"][:])
    if reads is not None:
        reads.note_array(f"{run_path}/frame_indices", stored_frames)
    frames = np.asarray(stored_frames, dtype=np.int64).reshape(-1)
    if source.source_rows is not None and frames.shape[0] == int(source.mask_store.n_rows):
        frames = frames[source.source_rows]
    if not np.array_equal(frames, np.asarray(source.frame_indices, dtype=np.int64).reshape(-1)):
        raise ValueError(f"{label}: frame_indices differ from its crop run's.")


@dataclass(frozen=True)
class _SelectionSource:
    """What the selection digest needs of a source, read before any supervision-deciding read."""

    source_zarr: Path
    dataset_id: str
    subject_run: str
    row_count: int
    # As in SubjectResolvedSource: the stored rows in the selection when rows
    # are left out for their crop pixels (``row_count`` counts these); else None.
    source_rows: Optional[np.ndarray] = None


def _registered_source_ids(source_specs: Sequence[SubjectMergeSourceSpec], registry_path: Path) -> List[str]:
    """Each source's registered per-recording dataset id, by a read-only registry lookup.

    Under ``--record-source-selection`` with ``--registry`` the id is the one
    registry row for the store's path (``registered_per_recording_store``),
    never a ``Registry.scan_zarr`` rescan; an unregistered store is refused.
    """

    import sqlite3

    from fisheye.registry.promptable_mask_models import PromptableMaskModelError, registered_per_recording_store

    if not Path(registry_path).is_file():
        raise ValueError(f"registry does not exist: {registry_path}")
    conn = sqlite3.connect(f"file:{Path(registry_path)}?mode=ro", uri=True)
    try:
        ids = []
        for spec in source_specs:
            path = Path(spec.source_zarr).expanduser().resolve()
            try:
                ids.append(registered_per_recording_store(conn, path=path, dataset_id=None)["dataset_id"])
            except PromptableMaskModelError as exc:
                raise ValueError(
                    f"record_source_selection takes registered per-recording stores only: {exc}"
                ) from None
        return ids
    finally:
        conn.close()


def _selection_sources_before_reading(
    source_specs: Sequence[SubjectMergeSourceSpec], *, registry_path: Optional[Path]
) -> List[_SelectionSource]:
    """Name, dataset id and row count of each source: the first thing a recorded export reads.

    Only the run name, its dense ``masks_roi`` shape, its ``source_crop_run``,
    the dataset id and what says which rows are left out for their crop
    pixels (the crop run's pixel evidence; the run's ``mask_labels`` and
    ``source_crop_row_ids``) are read, so the first digest is taken before
    approval, channel availability, seed validity or edits are read. Rows
    left out for their crop pixels are outside the selection.
    """

    registered = _registered_source_ids(source_specs, registry_path) if registry_path is not None else None
    sources: List[_SelectionSource] = []
    for position, spec in enumerate(source_specs):
        path = Path(spec.source_zarr).expanduser().resolve()
        root = zarr.open_group(str(path), mode="r", use_consolidated=False)
        stage_group = _normalize_subject_stage_group(spec.stage_group)
        run, group = _resolve_source_run(root, stage_group=stage_group, run_name=spec.subject_run)
        if "masks_roi" not in group:
            raise ValueError(f"{path.name}: {stage_group}/{run} has no dense masks_roi; its selection cannot be recorded.")
        own_crop_run, own_crop_group = _resolve_crop_run(root, requested=None, source_group=group)
        if _as_text(spec.crop_run) is not None and _as_text(spec.crop_run) != own_crop_run:
            raise ValueError(f"{path.name}: --crop-run {spec.crop_run!r} is not the run's own crop run "
                             f"{own_crop_run!r}, which the selection digest covers.")
        row_count = int(group["masks_roi"].shape[0])
        try:
            exclusion = rows_excluded_for_unnamed_crop_pixels(
                group, stage_group=stage_group, mask_labels=_normalize_mask_labels(group.attrs.get("mask_labels")),
                rows=row_count, label=f"{path.name}: {stage_group}/{run}",
                crop_group=own_crop_group, crop_run=own_crop_run,
            )
        except SeedValidityError as exc:
            raise ValueError(str(exc)) from exc
        source_rows = _rows_left_after_exclusion(
            exclusion, rows=row_count, label=f"{path.name}: {stage_group}/{run}")
        if source_rows is not None:
            row_count = int(source_rows.shape[0])
        if registered is None and _as_text(root.attrs.get("dataset_id")) is None:
            # The fallback id (the bare session id) is not the registered one, and the
            # mismatch would show only at registration, after training.
            raise ValueError(
                f"{path.name}: record_source_selection needs --registry for a store with no dataset_id "
                "attribute, so that its registered dataset id is recorded."
            )
        sources.append(_SelectionSource(
            source_zarr=path,
            dataset_id=(registered[position] if registered is not None
                        else _resolve_source_dataset_id(source_root=root, source_path=path, registry_path=None)),
            subject_run=str(run),
            row_count=row_count,
            source_rows=source_rows,
        ))
    return sources


def _source_selections(
    sources: Sequence[Any],
    *,
    target_schema_id: str,
    split_indices: Mapping[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """One ``palette.training_selection_sha256.v2`` record per source: every exported row, with its splits.

    The selection is the rows the export writes. Rows left out for their crop
    pixels are not in it: the digest's splits must cover its rows, and a row
    that is not exported is in no split. A source with no row left to export
    has no selection, and the digest refuses it.
    """

    from fisheye.shared.training_selection_digest import training_selection_digest

    selections: List[Dict[str, Any]] = []
    offset = 0
    for source in sources:
        count = int(source.row_count)
        stored_rows = _exported_rows(source)
        local: Dict[str, List[int]] = {}
        for name in ("train", "val", "test"):
            rows = np.asarray(split_indices[name], dtype=np.int64)
            members = sorted(stored_rows[int(row) - offset] for row in rows if offset <= int(row) < offset + count)
            if members:
                local[name] = members
        digest = training_selection_digest(
            source.source_zarr,
            dataset_id=source.dataset_id,
            runs=[{"refined_run": source.subject_run, "rows": stored_rows, "splits": local}],
            target_label_schema_id=target_schema_id,
        )
        selections.append({"dataset_id": source.dataset_id, "store_path": str(source.source_zarr), **digest})
        offset += count
    return selections


def _write_selection_receipt(
    out_path: Path,
    *,
    resolved_sources: Sequence[SubjectResolvedSource],
    selections_before: Sequence[Mapping[str, Any]],
    target_schema_id: str,
    split_indices: Mapping[str, np.ndarray],
    created_at_utc: str,
) -> Dict[str, Any]:
    """Re-take the digests after the copy, write the receipt inside the export, return the attrs to record."""

    from fisheye.shared.training_selection_digest import (
        EXPORT_SOURCE_DIGESTS_KEY,
        SELECTION_RECEIPT_FILENAME,
        SELECTION_RECEIPT_SCHEMA,
        build_selection_receipt,
    )
    after = _source_selections(resolved_sources, target_schema_id=target_schema_id, split_indices=split_indices)
    changed = [
        before["dataset_id"] for before, now in zip(selections_before, after)
        if before["tree_sha256"] != now["tree_sha256"]
    ]
    if changed:
        raise ValueError(
            f"source selection changed while the export read it ({changed}); the export at {out_path} is "
            "incomplete (no completion marker, no receipt). Export again when the sources are not being edited."
        )
    receipt = build_selection_receipt(selections_before, export_tool=EXPORT_TOOL, created_at_utc=created_at_utc)
    receipt_path = out_path / SELECTION_RECEIPT_FILENAME
    with receipt_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return {
        EXPORT_SOURCE_DIGESTS_KEY: receipt["selections"],
        "selection_receipt": {
            "path": SELECTION_RECEIPT_FILENAME,
            "schema": SELECTION_RECEIPT_SCHEMA,
            "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        },
    }


def export_merged_subject_mask_training_zarr_from_sources(
    *,
    source_specs: Sequence[SubjectMergeSourceSpec],
    out_zarr: Path,
    subject_label_schema: str = "auto",
    input_format: Optional[str] = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    split_seed: int = 123,
    run_name: Optional[str] = None,
    overwrite: bool = False,
    registry: Optional[Path] = None,
    training_set_id: Optional[str] = None,
    training_set_name: Optional[str] = None,
    allow_unapproved_refined: bool = False,
    split_strategy: str = SPLIT_STRATEGY_GLOBAL_RANDOM,
    test_recordings: Sequence[str] = (),
    val_recordings: Sequence[str] = (),
    record_source_selection: bool = False,
) -> Dict[str, Any]:
    """Merge subject-mask source runs into one training export.

    Every export records what it read from each source store, digested as it
    was read, in ``training_export["source_run_digests"]``
    (``fisheye.shared.training_export_source_digest``; what the mask export
    records is listed in ``docs/training_data_workflow.md``). Nothing else in
    the export depends on that record.

    Two explicit options added 2026-12-23 (design
    ``docs/design/2026-12-23-sam3-retrain-export``); without them the export
    is, apart from that record, byte-for-byte what it was:

    - ``split_strategy="by_recording"`` with ``test_recordings`` and
      ``val_recordings``: every row of a recording goes to the split named for
      it, every other recording to train; the ratios and seed are not used.
    - ``record_source_selection=True``: records, per source, the
      ``palette.training_selection_sha256.v2`` digest of what the export read
      (every row of the refined run, with its splits) in
      ``training_export.source_training_selection_digests`` and in the receipt
      ``training_export_selection_receipt.json`` inside the export. It needs
      approved ``refined_subject_masks_runs`` sources, an explicit label
      schema, and source runs whose rows are their crop rows. The digests are
      taken before and after the copy and must agree.
    """

    if not source_specs:
        raise ValueError("At least one source spec is required.")
    normalized_schema = _normalize_label_schema(subject_label_schema)
    if normalized_schema is None:
        raise ValueError(
            f"Unsupported subject_label_schema '{subject_label_schema}'. "
            f"Expected one of {', '.join(LABEL_SCHEMA_CHOICES)}."
        )
    if split_strategy not in SPLIT_STRATEGY_CHOICES:
        raise ValueError(f"Unsupported split_strategy {split_strategy!r}; expected one of {SPLIT_STRATEGY_CHOICES}.")
    if split_strategy != SPLIT_STRATEGY_BY_RECORDING and (test_recordings or val_recordings):
        raise ValueError("test_recordings and val_recordings need split_strategy='by_recording'.")
    if record_source_selection:
        if normalized_schema == "auto":
            raise ValueError("record_source_selection needs the label schema named explicitly, not 'auto'.")
        if allow_unapproved_refined or any(spec.allow_unapproved_refined for spec in source_specs):
            raise ValueError("record_source_selection does not take unapproved refined components.")
        stages = sorted({_normalize_subject_stage_group(spec.stage_group) for spec in source_specs})
        if stages != ["refined_subject_masks_runs"]:
            raise ValueError(
                "record_source_selection reads refined_subject_masks_runs sources only; got "
                f"{stages}."
            )

    out_path = Path(out_zarr).expanduser().resolve()
    registry_path = Path(registry).expanduser().resolve() if registry is not None else None
    if out_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {out_path}")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    # A recorded selection is digested first, before anything that decides
    # supervision (approval, channels, seed validity, edits, masks) is read.
    selection_sources: Optional[List[_SelectionSource]] = None
    selections_before: Optional[List[Dict[str, Any]]] = None
    if record_source_selection:
        selection_sources = _selection_sources_before_reading(source_specs, registry_path=registry_path)
        ids = [source.dataset_id for source in selection_sources]
        if len(set(ids)) != len(ids):
            raise ValueError(f"record_source_selection needs one source per dataset; dataset ids repeat: {ids}.")
        if split_strategy == SPLIT_STRATEGY_BY_RECORDING:
            first_split = _split_by_recording(
                selection_sources, test_recordings=test_recordings, val_recordings=val_recordings)[:3]
        else:
            first_split = _make_split_indices(
                int(sum(source.row_count for source in selection_sources)), train_ratio=train_ratio,
                val_ratio=val_ratio, test_ratio=test_ratio, seed=split_seed)
        selections_before = _source_selections(
            selection_sources, target_schema_id=str(normalized_schema),
            split_indices=dict(zip(("train", "val", "test"), first_split)))

    source_roots: List[Tuple[Path, zarr.Group, str, List[str], np.ndarray]] = []
    for spec in source_specs:
        root = zarr.open_group(
            str(Path(spec.source_zarr).expanduser().resolve()),
            mode="r",
            use_consolidated=False,
        )
        stage_group = _normalize_subject_stage_group(spec.stage_group)
        _subject_run, subject_group = _resolve_source_run(
            root,
            stage_group=stage_group,
            run_name=spec.subject_run,
        )
        schema_id, mask_labels, available = _resolve_source_schema(
            subject_group,
            stage_group=stage_group,
        )
        source_roots.append((Path(spec.source_zarr).expanduser().resolve(), root, schema_id, mask_labels, available))

    target_schema_id = _resolve_target_schema(
        normalized_schema,
        source_schema_ids=[item[2] for item in source_roots],
    )
    resolved_sources = [
        _resolve_source_spec(
            spec,
            # A recorded selection names its sources by the ids resolved first
            # (read-only registry lookup), never by a rescan of each store.
            registry_path=None if selection_sources is not None else registry_path,
            target_schema_id=target_schema_id,
            requested_input_format=input_format,
            allow_unapproved_refined=allow_unapproved_refined,
            # What is read from each source from here on is noted for
            # training_export.source_run_digests.
            record_reads=True,
        )
        for spec in source_specs
    ]
    if selection_sources is not None:
        resolved_sources = [replace(source, dataset_id=first.dataset_id)
                            for source, first in zip(resolved_sources, selection_sources)]

    ref_source = resolved_sources[0]
    total_samples = int(sum(item.row_count for item in resolved_sources))
    if total_samples <= 0:
        raise ValueError("Selected subject-mask sources contain no rows.")

    for item in resolved_sources[1:]:
        if tuple(int(v) for v in item.roi_images.shape[1:]) != tuple(int(v) for v in ref_source.roi_images.shape[1:]):
            raise ValueError("All source roi_images arrays must share identical shape after the row axis.")
        if tuple(int(v) for v in item.mask_shape_hw) != tuple(int(v) for v in ref_source.mask_shape_hw):
            raise ValueError("All source mask stores must share identical HxW.")
        if item.input_format != ref_source.input_format:
            raise ValueError(
                f"Mixed input formats are not supported yet ({ref_source.input_format} vs {item.input_format})."
            )

    export_run_name = run_name or f"training_export_{_utc_now().replace(':', '').replace('-', '')}"
    merged_session_id = _session_id_for_export(out_path, training_set_id=training_set_id)
    target_labels = list(TARGET_SCHEMAS[target_schema_id])

    roi_shape = tuple(int(v) for v in ref_source.roi_images.shape[1:])
    bbox_shape = tuple(int(v) for v in ref_source.bbox_norm_coords.shape[1:])
    mask_shape = tuple(int(v) for v in ref_source.mask_shape_hw)
    roi_dtype = ref_source.roi_images.dtype
    mask_dtype = np.dtype(np.uint8)
    recording_split: Optional[Dict[str, Any]] = None
    if split_strategy == SPLIT_STRATEGY_BY_RECORDING:
        train_idx, val_idx, test_idx, recording_split, _names = _split_by_recording(
            resolved_sources, test_recordings=test_recordings, val_recordings=val_recordings
        )
    else:
        train_idx, val_idx, test_idx = _make_split_indices(
            total_samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=split_seed,
        )
    split_indices = {"train": train_idx, "val": val_idx, "test": test_idx}
    if selection_sources is not None:
        resolved = [(s.source_zarr, s.dataset_id, s.subject_run, int(s.row_count)) for s in resolved_sources]
        first = [(s.source_zarr, s.dataset_id, s.subject_run, int(s.row_count)) for s in selection_sources]
        same_rows = all(_exported_rows(a) == _exported_rows(b) for a, b in zip(resolved_sources, selection_sources))
        if resolved != first or not same_rows or target_schema_id != normalized_schema or any(
                not np.array_equal(split_indices[name], first_split[index])
                for index, name in enumerate(("train", "val", "test"))):
            raise ValueError("the sources changed between the first selection digest and reading them; export again.")
        for source in resolved_sources:
            _require_selection_rows_align(source)

    root = zarr.open_group(str(out_path), mode="w", use_consolidated=False)
    root.attrs.update(
        {
            "zarr_purpose": "training",
            "training_task": "subject_masks",
            "session_uuid": str(merged_session_id),
            "session_id": str(merged_session_id),
        }
    )

    crop_parent = require_runs_parent(root, "crop_runs")
    crop_group = crop_parent.create_group(export_run_name)
    mark_run_started(crop_group, run_name=export_run_name, stage="crop")
    vector_chunks = (max(1, min(8192, total_samples)),)
    bbox_chunks = (max(1, min(8192, total_samples)), max(1, bbox_shape[0] if bbox_shape else 4))

    roi_dest = crop_group.create_array(
        "roi_images",
        shape=(total_samples, *roi_shape),
        dtype=roi_dtype,
        chunks=(max(1, min(256, total_samples)), *roi_shape),
        overwrite=True,
    )
    bbox_dest = crop_group.create_array(
        "bbox_norm_coords",
        shape=(total_samples, *bbox_shape),
        dtype=ref_source.bbox_norm_coords.dtype,
        chunks=bbox_chunks,
        overwrite=True,
    )
    crop_bbox_dest = crop_group.create_array(
        "crop_bbox_norm_coords",
        shape=(total_samples, *bbox_shape),
        dtype=ref_source.crop_bbox_norm_coords.dtype,
        chunks=bbox_chunks,
        overwrite=True,
    )
    frame_indices_dest = crop_group.create_array(
        "frame_indices",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=vector_chunks,
        overwrite=True,
    )
    detection_source_dest = crop_group.create_array(
        "detection_source",
        shape=(total_samples,),
        dtype=np.int8,
        chunks=vector_chunks,
        overwrite=True,
    )

    subject_parent = require_runs_parent(root, "subject_mask_runs")
    subject_group = subject_parent.create_group(export_run_name)
    mark_run_started(subject_group, run_name=export_run_name, stage="subject_masks")
    masks_dest = subject_group.create_array(
        "masks_roi",
        shape=(total_samples, len(target_labels), *mask_shape),
        dtype=mask_dtype,
        chunks=refined_subject_mask_storage_chunks(total_samples, int(mask_shape[0]), int(mask_shape[1])),
        overwrite=True,
    )
    target_valid_dest = subject_group.create_array(
        "target_valid_channels",
        shape=(total_samples, len(target_labels)),
        dtype=np.bool_,
        chunks=(max(1, min(8192, total_samples)), len(target_labels)),
        overwrite=True,
    )

    split_group = root.create_group("splits")
    split_group.create_array("train_indices", data=train_idx, overwrite=True)
    split_group.create_array("val_indices", data=val_idx, overwrite=True)
    split_group.create_array("test_indices", data=test_idx, overwrite=True)

    source_index = root.create_group("source_index")
    source_dataset_idx_dest = source_index.create_array(
        "source_dataset_idx",
        shape=(total_samples,),
        dtype=np.int32,
        chunks=vector_chunks,
        overwrite=True,
    )
    source_frame_idx_dest = source_index.create_array(
        "source_frame_idx",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=vector_chunks,
        overwrite=True,
    )
    source_roi_idx_dest = source_index.create_array(
        "source_roi_idx",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=vector_chunks,
        overwrite=True,
    )
    source_refined_row_ids_dest = source_index.create_array(
        "source_refined_row_ids",
        shape=(total_samples,),
        dtype=np.int64,
        chunks=vector_chunks,
        overwrite=True,
    )
    source_detect_row_index_dest = source_index.create_array(
        "source_detect_row_index",
        shape=(total_samples,),
        dtype=np.int32,
        chunks=vector_chunks,
        overwrite=True,
    )
    label_origin_dest = source_index.create_array(
        "label_origin_codes",
        shape=(total_samples, len(target_labels)),
        dtype=np.uint8,
        chunks=(max(1, min(8192, total_samples)), len(target_labels)),
        overwrite=True,
    )
    supervision_mode_dest = source_index.create_array(
        "supervision_mode_codes",
        shape=(total_samples, len(target_labels)),
        dtype=np.uint8,
        chunks=(max(1, min(8192, total_samples)), len(target_labels)),
        overwrite=True,
    )

    offset = 0
    source_stage_groups: List[str] = []
    source_run_names: List[str] = []
    source_schema_ids: List[str] = []
    source_projection_modes: List[str] = []
    source_dataset_ids: List[str] = []
    source_paths: List[str] = []
    source_crop_runs: List[str] = []
    source_mask_store_encodings: List[str] = []
    source_mask_storage_surfaces: List[str] = []
    supervision_counts = _empty_supervision_count_arrays(len(target_labels))
    mask_row_chunk = max(1, int(getattr(masks_dest, "chunks", (min(256, total_samples),))[0]))

    source_digest_records: List[Dict[str, Any]] = []
    rows_left_out_records: List[Dict[str, Any]] = []
    not_judged_records: List[Dict[str, Any]] = []
    for source_idx, source in enumerate(resolved_sources):
        count = int(source.row_count)
        row_slice = slice(offset, offset + count)
        # The stored rows written, when rows are left out because their crop
        # pixels have no named format; None when every stored row is written.
        # Every array is still read and digested whole: the rows left out are
        # read with the rest and not written.
        kept = source.source_rows
        stored_count = int(source.mask_store.n_rows)
        # What the copy reads is digested as it is read, before any projection,
        # for training_export.source_run_digests; nothing is read a second time.
        reads = source.source_reads
        run_path = f"{source.stage_group}/{source.subject_run}"
        crop_path = f"crop_runs/{source.crop_run}"
        images_hasher = SourceRowsHasher("images")
        labels_hasher = SourceRowsHasher("labels")
        roi_block = np.asarray(source.roi_images[:])
        images_hasher.add(f"{crop_path}/roi_images", roi_block, rows=ROWS_ALL)
        roi_dest[row_slice] = roi_block if kept is None else roi_block[kept]
        del roi_block
        bbox_block = reads.take(f"{crop_path}/bbox_norm_coords", source.bbox_norm_coords[:])
        bbox_dest[row_slice] = bbox_block if kept is None else bbox_block[kept]
        # A crop run without crop_bbox_norm_coords gives its bbox_norm_coords
        # for both; they are then read once.
        crop_bbox_block = (
            bbox_block
            if source.crop_bbox_norm_coords is source.bbox_norm_coords
            else reads.take(f"{crop_path}/crop_bbox_norm_coords", source.crop_bbox_norm_coords[:])
        )
        crop_bbox_dest[row_slice] = crop_bbox_block if kept is None else crop_bbox_block[kept]
        del bbox_block, crop_bbox_block
        frame_indices_dest[row_slice] = np.arange(offset, offset + count, dtype=np.int64)
        detection_source_dest[row_slice] = source.detection_source
        source_dataset_idx_dest[row_slice] = int(source_idx)
        source_frame_idx_dest[row_slice] = source.frame_indices
        source_roi_idx_dest[row_slice] = np.arange(count, dtype=np.int64) if kept is None else kept
        source_refined_row_ids_dest[row_slice] = source.source_refined_row_ids
        source_detect_row_index_dest[row_slice] = source.source_detect_row_index

        labels_hasher.begin(
            f"{run_path}/{source.mask_store_surface}",
            np.uint8,
            (stored_count, len(source.source_mask_labels), *source.mask_shape_hw),
            rows=ROWS_ALL,
            read=READ_MASK_STORE_DENSE,
        )
        # Rows written so far: the exported-row position of the next row kept.
        written = 0
        for chunk_start in range(0, stored_count, mask_row_chunk):
            chunk_stop = min(stored_count, chunk_start + mask_row_chunk)
            source_masks = np.asarray(
                source.mask_store.read_dense(rows=slice(chunk_start, chunk_stop)),
                dtype=np.uint8,
            )
            labels_hasher.update(source_masks)
            if kept is not None:
                kept_here = kept[(kept >= chunk_start) & (kept < chunk_stop)] - chunk_start
                if kept_here.size == 0:
                    continue
                source_masks = source_masks[kept_here]
            start, stop = written, written + int(source_masks.shape[0])
            written = stop
            dest_chunk = slice(offset + start, offset + stop)
            projected_masks, projected_valid = _project_masks_and_validity(
                source_masks,
                source_schema_id=source.source_schema_id,
                source_available=source.available_channels,
                target_schema_id=target_schema_id,
                source_row_valid=(
                    source.row_valid[start:stop] if source.row_valid is not None else None
                ),
            )
            masks_dest[dest_chunk] = projected_masks
            target_valid_dest[dest_chunk] = projected_valid
            _update_supervision_count_arrays(
                supervision_counts,
                masks_roi=projected_masks,
                target_valid_channels=projected_valid,
            )

            label_codes = np.zeros((stop - start, len(target_labels)), dtype=np.uint8)
            supervision_codes = np.zeros((stop - start, len(target_labels)), dtype=np.uint8)
            label_codes[projected_valid] = np.uint8(LABEL_ORIGIN_CODES["auto"])
            supervision_codes[projected_valid] = np.uint8(SUPERVISION_MODE_CODES["dense"])
            label_origin_dest[dest_chunk] = label_codes
            supervision_mode_dest[dest_chunk] = supervision_codes

        source_stage_groups.append(str(source.stage_group))
        source_run_names.append(str(source.subject_run))
        source_schema_ids.append(str(source.source_schema_id))
        source_projection_modes.append(str(source.projection_mode))
        source_dataset_ids.append(str(source.dataset_id))
        source_paths.append(str(source.source_zarr))
        source_crop_runs.append(str(source.crop_run))
        source_mask_store_encodings.append(str(source.mask_store_encoding))
        source_mask_storage_surfaces.append(str(source.mask_store_surface))
        labels_hasher.end()
        source_digest_records.append(
            mask_source_record(
                source_index=source_idx,
                dataset_id=str(source.dataset_id),
                reads=reads,
                labels=labels_hasher,
                images=images_hasher,
                extra={
                    "source_stage_group": str(source.stage_group),
                    "mask_store_encoding": str(source.mask_store_encoding),
                    "mask_storage_surface": str(source.mask_store_surface),
                    "projection_mode": str(source.projection_mode),
                    "row_validity_rule": source.row_valid_rule,
                    "approval_gate_applied": bool(source.approval_gate_applied),
                    "approval_gate_bypassed": bool(
                        source.stage_group == "refined_subject_masks_runs"
                        and not source.approval_gate_applied
                    ),
                    COMPONENT_REVIEW_STATES_KEY: dict(source.component_review_states or {}),
                },
            )
        )
        if source.pixel_naming_not_judged is not None:
            not_judged_records.append(crop_pixel_naming_not_judged_record(
                source_index=source_idx,
                source_crop_run=str(source.crop_run),
                rule=str(source.pixel_naming_not_judged.crop_rule),
                reason=str(source.pixel_naming_not_judged.not_judged_reason),
            ))
        if source.rows_left_out is not None:
            # Every stored row of a mask run is a row of the export, so every excluded row is left out.
            excluded_rows = np.asarray(source.rows_left_out.crop_excluded_rows, dtype=np.bool_)
            rows_left_out_records.append(rows_left_out_record(
                source_index=source_idx,
                source_crop_run=str(source.crop_run),
                rule=str(source.rows_left_out.crop_rule),
                excluded_rows=excluded_rows,
                excluded_row_reasons=source.rows_left_out.excluded_row_reasons,
                left_out_rows=np.flatnonzero(excluded_rows),
            ))
        offset += count

    _write_string_array(source_index, "source_dataset_id", source_dataset_ids)
    _write_string_array(source_index, "source_zarr_path", source_paths)
    _write_string_array(source_index, "source_stage_group", source_stage_groups)
    _write_string_array(source_index, "source_run_name", source_run_names)
    _write_string_array(source_index, "source_crop_run", source_crop_runs)
    _write_string_array(source_index, "source_label_schema_id", source_schema_ids)
    _write_string_array(source_index, "source_projection_mode", source_projection_modes)
    _write_string_array(source_index, "source_mask_store_encoding", source_mask_store_encodings)
    _write_string_array(source_index, "source_mask_storage_surface", source_mask_storage_surfaces)
    source_index.attrs.update(
        {
            "mapping_version": 1,
            "source_count": int(len(resolved_sources)),
            "label_origin_codebook": _codebook_attr(LABEL_ORIGIN_CODES),
            "supervision_mode_codebook": _codebook_attr(SUPERVISION_MODE_CODES),
        }
    )

    supervision_summary = _summarize_channel_supervision_from_counts(
        counts=supervision_counts,
        total_rows=total_samples,
        mask_labels=target_labels,
    )
    source_subject_mask_run = _collapse_source_attr(source_run_names)
    source_crop_run = _collapse_source_attr(source_crop_runs)

    crop_group.attrs.update(
        {
            "source_count": int(len(resolved_sources)),
            "source_crop_run": source_crop_run,
            "source_crop_runs": list(source_crop_runs),
            "source_zarr_path": _collapse_source_attr(source_paths),
            "source_zarr_paths": list(source_paths),
            "bbox_norm_coords_semantics": "source_crop_bbox_xywhn",
            "crop_bbox_norm_coords_semantics": "source_crop_stage_bbox_xywhn",
        }
    )
    subject_group.attrs.update(
        {
            "label_schema_id": target_schema_id,
            "mask_labels": target_labels,
            "mask_storage_format": TRAINING_MASK_STORAGE_FORMAT,
            "mask_storage_surface": TRAINING_MASK_STORAGE_SURFACE,
            "mask_store_encoding": TRAINING_MASK_STORAGE_FORMAT,
            "mask_store_contract_encoding": DENSE_MASK_ENCODING_V1,
            "mask_store_contract_encodings": [DENSE_MASK_ENCODING_V1],
            "mask_storage_authority": TRAINING_MASK_STORAGE_SURFACE,
            "editable_mask_surface": TRAINING_MASK_STORAGE_SURFACE,
            "training_mask_surface": TRAINING_MASK_STORAGE_SURFACE,
            "masks_roi_materialized": True,
            "mask_bitpacked_materialized": False,
            "mask_rle_materialized": False,
            "derived_mask_caches_stale": False,
            "metrics_stale": False,
            "contours_stale": False,
            "allow_partial_supervision": True,
            "source_mask_stage": source_stage_groups[0] if len(set(source_stage_groups)) == 1 else "mixed",
            "source_subject_mask_run": source_subject_mask_run,
            "source_crop_run": source_crop_run,
            "source_mask_store_encoding": _collapse_source_attr(source_mask_store_encodings),
            "source_mask_store_encodings": list(source_mask_store_encodings),
            "source_mask_storage_surface": _collapse_source_attr(source_mask_storage_surfaces),
            "source_mask_storage_surfaces": list(source_mask_storage_surfaces),
            "valid_channel_counts": supervision_summary["supervised_row_counts"],
            "positive_channel_counts": supervision_summary["positive_row_counts"],
            "dense_channel_counts": supervision_summary["supervised_row_counts"],
            "explicit_negative_channel_counts": {
                label: 0 for label in target_labels
            },
            "projection_summary": {
                "target_label_schema_id": target_schema_id,
                "source_projection_modes": sorted(set(source_projection_modes)),
                "coverage_class": supervision_summary["coverage_class"],
            },
        }
    )

    training_summary = {
        "label_schema_id": target_schema_id,
        "mask_labels": target_labels,
        **supervision_summary,
    }
    training_export = {
        "tool": "fisheye.utils.export_subject_mask_training_zarr",
        "created_at_utc": _utc_now(),
        "input_format": ref_source.input_format,
        "label_schema_id": target_schema_id,
        "mask_labels": target_labels,
        "mask_storage_format": TRAINING_MASK_STORAGE_FORMAT,
        "mask_storage_surface": TRAINING_MASK_STORAGE_SURFACE,
        "mask_store_contract_encoding": DENSE_MASK_ENCODING_V1,
        "mask_storage_authority": TRAINING_MASK_STORAGE_SURFACE,
        "allow_partial_supervision": True,
        "source_stage": source_stage_groups[0] if len(set(source_stage_groups)) == 1 else "mixed",
        "source_count": int(len(resolved_sources)),
        "source_zarr_paths": source_paths,
        "source_stage_groups": list(source_stage_groups),
        "source_subject_mask_run": source_subject_mask_run,
        "source_subject_mask_runs": list(source_run_names),
        "source_crop_run": source_crop_run,
        "source_crop_runs": list(source_crop_runs),
        "source_mask_store_encoding": _collapse_source_attr(source_mask_store_encodings),
        "source_mask_store_encodings": list(source_mask_store_encodings),
        "source_mask_storage_surface": _collapse_source_attr(source_mask_storage_surfaces),
        "source_mask_storage_surfaces": list(source_mask_storage_surfaces),
        "split_seed": int(split_seed),
        "split": {
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio),
            "seed": int(split_seed),
            "strategy": "global_random",
        },
        "source_label_schema_ids": sorted(set(source_schema_ids)),
        "source_projection_modes": sorted(set(source_projection_modes)),
        "channel_supervision_summary": training_summary,
        "training_set_id": _as_text(training_set_id),
    }
    seeded_sources = [
        {
            "source_index": int(index),
            "source_stage_group": str(source.stage_group),
            "source_run": str(source.subject_run),
            "rule": str(source.row_valid_rule),
            "unsupervised_rows_by_channel": {
                str(label): int(np.sum(~source.row_valid[:, channel]))
                for channel, label in enumerate(source.source_mask_labels)
                if bool(source.available_channels[channel])
            },
            # Only for a source that holds a mark, so other exports are unchanged.
            **({"marked_absent_rows_by_channel": {
                str(label): int(np.sum(source.marked_absent[:, channel]))
                for channel, label in enumerate(source.source_mask_labels)
                if bool(source.available_channels[channel])
            }} if source.marked_absent is not None else {}),
        }
        for index, source in enumerate(resolved_sources)
        if source.row_valid is not None
    ]
    # Written only when a source carries seed validity, so other exports are unchanged.
    if seeded_sources:
        training_export["seed_validity"] = seeded_sources
    # Written only when a source left rows out because their crop pixels have no
    # named format, so other exports are unchanged.
    if rows_left_out_records:
        training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY] = rows_left_out_records
    # Written only when the crop pixel reader refused the crop run of a source
    # that is still exported: a crop run that cannot be named by row, so that it
    # can hold no full-frame row (one that can is refused, and so is a run from a
    # v4 seed). Other exports are unchanged. Such a source exports every row, as
    # before the rule existed.
    if not_judged_records:
        training_export[CROP_PIXEL_NAMING_NOT_JUDGED_KEY] = not_judged_records
    # The 2026-12-23 options write their records only when asked for.
    if recording_split is not None:
        training_export.pop("split_seed", None)
        training_export["split"] = recording_split
    if selections_before is not None:
        training_export.update(_write_selection_receipt(
            out_path,
            resolved_sources=resolved_sources,
            selections_before=selections_before,
            target_schema_id=target_schema_id,
            split_indices=split_indices,
            created_at_utc=str(training_export["created_at_utc"]),
        ))
    # What was read from each source, digested as it was read; written by every
    # merged export, no contract version bump
    # (fisheye.shared.training_export_source_digest).
    training_export[SOURCE_RUN_DIGESTS_KEY] = build_source_run_digests(
        source_digest_records, export_tool=EXPORT_TOOL
    )
    root.attrs["training_export"] = training_export

    registry_summary: Optional[Dict[str, Any]] = None
    if registry_path is not None:
        registry_summary = _register_merged_dataset_in_registry(
            registry_path=registry_path,
            merged_zarr=out_path,
            source_zarr_paths=[source.source_zarr for source in resolved_sources],
            set_id=_as_text(training_set_id),
            set_name=_as_text(training_set_name),
            training_summary=training_summary,
            registered_source_dataset_ids=(
                [source.dataset_id for source in resolved_sources] if selection_sources is not None else None),
        )
        training_export["registry_registration"] = registry_summary
        root.attrs["training_export"] = training_export

    run_provenance = build_writer_run_provenance(
        command="fisheye.utils.export_subject_mask_training_zarr",
        params=training_export,
        input_run_ids={
            "source_zarr_paths": source_paths,
            "source_stage_groups": list(source_stage_groups),
            "source_subject_mask_runs": list(source_run_names),
            "source_crop_runs": list(source_crop_runs),
        },
    )
    mark_run_complete(
        crop_group,
        parent_group=crop_parent,
        run_name=export_run_name,
        run_provenance=run_provenance,
    )
    mark_run_complete(
        subject_group,
        parent_group=subject_parent,
        run_name=export_run_name,
        run_provenance=run_provenance,
    )

    extra: Dict[str, Any] = {}
    if record_source_selection:
        from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID, inventory_tree

        # The export is complete and does not change from here: its tree digest is
        # what a model registration records as the merged input's export-time digest
        # and what the COCO conversion takes as the expected input digest.
        inventory = inventory_tree(out_path)
        extra["export_tree_digest"] = {
            "digest_schema_id": TREE_DIGEST_SCHEMA_ID,
            "tree_sha256": inventory.tree_sha256,
            "file_count": inventory.file_count,
            "byte_count": inventory.apparent_bytes,
        }
        extra["source_selection_count"] = len(resolved_sources)
    if recording_split is not None:
        extra["split"] = recording_split
    return {
        **extra,
        "out_zarr": str(out_path),
        "run_name": export_run_name,
        "total_samples": total_samples,
        "channels": int(len(target_labels)),
        "label_schema_id": target_schema_id,
        "coverage_class": supervision_summary["coverage_class"],
        "contains_only_eye_masks": supervision_summary["contains_only_eye_masks"],
        "source_count": int(len(resolved_sources)),
        "registry_registration": registry_summary,
        "channel_supervision_summary": training_summary,
        "source_subject_mask_run": source_subject_mask_run or None,
        "source_crop_run": source_crop_run or None,
        "source_mask_store_encoding": _collapse_source_attr(source_mask_store_encodings) or None,
        "source_mask_storage_surface": _collapse_source_attr(source_mask_storage_surfaces) or None,
    }


def export_merged_subject_mask_training_zarr(
    source_zarr: Path | str,
    out_zarr: Path | str,
    *,
    subject_run: Optional[str] = None,
    crop_run: Optional[str] = None,
    source_stage_group: str = "subject_mask_runs",
    subject_label_schema: str = "auto",
    input_format: Optional[str] = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    split_seed: int = 123,
    run_name: Optional[str] = None,
    overwrite: bool = False,
    registry: Optional[Path] = None,
    training_set_id: Optional[str] = None,
    training_set_name: Optional[str] = None,
    allow_unapproved_refined: bool = False,
    split_strategy: str = SPLIT_STRATEGY_GLOBAL_RANDOM,
    test_recordings: Sequence[str] = (),
    val_recordings: Sequence[str] = (),
    record_source_selection: bool = False,
) -> Dict[str, Any]:
    return export_merged_subject_mask_training_zarr_from_sources(
        source_specs=[
            SubjectMergeSourceSpec(
                source_zarr=Path(source_zarr),
                subject_run=subject_run,
                crop_run=crop_run,
                stage_group=source_stage_group,
            )
        ],
        out_zarr=Path(out_zarr),
        subject_label_schema=subject_label_schema,
        input_format=input_format,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed,
        run_name=run_name,
        overwrite=overwrite,
        registry=registry,
        training_set_id=training_set_id,
        training_set_name=training_set_name,
        allow_unapproved_refined=allow_unapproved_refined,
        split_strategy=split_strategy,
        test_recordings=test_recordings,
        val_recordings=val_recordings,
        record_source_selection=record_source_selection,
    )


def compare_export_with_sources(export_path: Path | str, source_paths: Sequence[Path | str]) -> Dict[str, Any]:
    """Whether an export holds exactly what its sources give now, row by row. Reads only.

    For each source (``source_paths`` in the export's source order) the source
    run is resolved as the export resolved it (same run, crop run, stage,
    target schema and validity rule, approval required) and its crop images,
    projected masks and target validity are compared with the export's rows
    for that source, which must be one contiguous block in source order.
    Dataset ids are not re-derived here: without the registry a store with
    no ``dataset_id`` attribute resolves to a different id than the registry
    gives it, and the caller has already checked source order and
    registration. ``source_index/source_roi_idx`` must be ``0..N-1`` per
    source, as the export writes it; for a source whose crop run leaves rows
    out because their pixels have no named format, it must be the stored
    rows that remain, in order, and those are the rows compared.
    Returns ``{"equal", "problems", "sources": [{"dataset_id", "equal"}]}``.
    """

    root = zarr.open_group(str(Path(export_path)), mode="r", use_consolidated=False)
    export = root.attrs.get("training_export") or {}
    run = _as_text(root["subject_mask_runs"].attrs.get("latest"))
    crop = _as_text(root["crop_runs"].attrs.get("latest"))
    masks_dest = root["subject_mask_runs"][run]["masks_roi"]
    valid_dest = root["subject_mask_runs"][run]["target_valid_channels"]
    images_dest = root["crop_runs"][crop]["roi_images"]
    index = root["source_index"]
    owner = np.asarray(index["source_dataset_idx"][:], dtype=np.int64)
    frames_dest = np.asarray(index["source_frame_idx"][:], dtype=np.int64)
    roi_idx_dest = np.asarray(index["source_roi_idx"][:], dtype=np.int64)
    ids = [str(v) for v in np.asarray(index["source_dataset_id"][:]).tolist()]
    runs = list(export.get("source_subject_mask_runs") or [])
    crops = list(export.get("source_crop_runs") or [])
    stages = list(export.get("source_stage_groups") or [])
    schema = str(export.get("label_schema_id") or "")
    problems: List[str] = []
    results: List[Dict[str, Any]] = []
    if not (len(ids) == len(runs) == len(crops) == len(stages) == len(source_paths)):
        return {"equal": False, "problems": ["the export's source records and the sources given differ in length"],
                "sources": []}
    offset = 0
    for position, path in enumerate(source_paths):
        count = int(np.sum(owner == position))
        label = f"source {ids[position]!r}"
        equal = True
        if not np.array_equal(np.nonzero(owner == position)[0], np.arange(offset, offset + count)):
            problems.append(f"{label}: its rows are not one block in source order")
            equal = False
        try:
            source = _resolve_source_spec(
                SubjectMergeSourceSpec(Path(path), subject_run=runs[position], crop_run=crops[position],
                                       stage_group=stages[position]),
                registry_path=None, target_schema_id=schema,
                requested_input_format=_as_text(export.get("input_format")),
            )
        except (ValueError, KeyError, OSError) as exc:
            problems.append(f"{label}: cannot be read as the export read it: {exc}")
            results.append({"dataset_id": ids[position], "equal": False})
            offset += count
            continue
        if source.row_count != count:
            problems.append(f"{label}: has {source.row_count} rows; the export holds {count} rows for it")
            equal = False
        elif not np.array_equal(frames_dest[offset:offset + count], np.asarray(source.frame_indices)):
            problems.append(f"{label}: frame indices differ")
            equal = False
        elif source.source_rows is None and not np.array_equal(
                roi_idx_dest[offset:offset + count], np.arange(count, dtype=np.int64)):
            problems.append(f"{label}: source_roi_idx is not 0..N-1 for its rows")
            equal = False
        elif source.source_rows is not None and not np.array_equal(
                roi_idx_dest[offset:offset + count], source.source_rows):
            problems.append(f"{label}: source_roi_idx is not the stored rows that remain once the rows "
                            "without a named pixel format are left out")
            equal = False
        else:
            for start in range(0, count, 256):
                stop = min(count, start + 256)
                dest = slice(offset + start, offset + stop)
                # The stored rows of this block: a slice, or the rows that remain.
                stored = slice(start, stop) if source.source_rows is None else source.source_rows[start:stop]
                masks, valid = _project_masks_and_validity(
                    np.asarray(source.mask_store.read_dense(rows=stored), dtype=np.uint8),
                    source_schema_id=source.source_schema_id, source_available=source.available_channels,
                    target_schema_id=schema,
                    source_row_valid=source.row_valid[start:stop] if source.row_valid is not None else None,
                )
                source_images = (
                    source.roi_images[stored] if source.source_rows is None
                    else source.roi_images.get_orthogonal_selection((stored,))
                )
                if not np.array_equal(np.asarray(source_images), np.asarray(images_dest[dest])):
                    problems.append(f"{label}: crop images differ from the export's (rows {start}..{stop - 1})")
                    equal = False
                    break
                if not np.array_equal(masks, np.asarray(masks_dest[dest])):
                    problems.append(f"{label}: masks differ from the export's (rows {start}..{stop - 1})")
                    equal = False
                    break
                if not np.array_equal(valid, np.asarray(valid_dest[dest], dtype=np.bool_)):
                    problems.append(f"{label}: target validity differs from the export's (rows {start}..{stop - 1})")
                    equal = False
                    break
        results.append({"dataset_id": ids[position], "equal": equal})
        offset += count
    if offset != int(owner.shape[0]):
        problems.append("the export holds rows that belong to no source")
    return {"equal": not problems, "problems": problems, "sources": results}


def validate_merged_subject_mask_training_zarr(
    zarr_path: Path | str,
    *,
    expected_input_format: Optional[str] = None,
    expected_total_samples: Optional[int] = None,
    expected_label_schema_id: Optional[str] = None,
) -> Dict[str, Any]:
    root = zarr.open_group(str(Path(zarr_path).expanduser().resolve()), mode="r", use_consolidated=False)
    errors: List[str] = []

    if str(root.attrs.get("zarr_purpose", "")).strip().lower() != "training":
        errors.append("root attr zarr_purpose must be 'training'.")
    if str(root.attrs.get("training_task", "")).strip().lower() != "subject_masks":
        errors.append("root attr training_task must be 'subject_masks'.")
    for group_name in ("crop_runs", "subject_mask_runs", "splits", "source_index"):
        if group_name not in root:
            errors.append(f"missing group {group_name}.")
    if errors:
        raise ValueError("Merged subject-mask zarr validation failed:\n- " + "\n- ".join(errors))

    crop_parent = root["crop_runs"]
    mask_parent = root["subject_mask_runs"]
    crop_latest = _as_text(crop_parent.attrs.get("latest"))
    mask_latest = _as_text(mask_parent.attrs.get("latest"))
    if not crop_latest or crop_latest not in crop_parent:
        errors.append("crop_runs/latest missing or points to a non-existent run.")
    if not mask_latest or mask_latest not in mask_parent:
        errors.append("subject_mask_runs/latest missing or points to a non-existent run.")
    if errors:
        raise ValueError("Merged subject-mask zarr validation failed:\n- " + "\n- ".join(errors))

    crop = crop_parent[str(crop_latest)]
    masks = mask_parent[str(mask_latest)]
    required_crop_arrays = (
        "roi_images",
        "bbox_norm_coords",
        "crop_bbox_norm_coords",
        "frame_indices",
        "detection_source",
    )
    required_mask_arrays = ("masks_roi", "target_valid_channels")
    for name in required_crop_arrays:
        if name not in crop:
            errors.append(f"missing required array crop_runs/{crop_latest}/{name}.")
    for name in required_mask_arrays:
        if name not in masks:
            errors.append(f"missing required array subject_mask_runs/{mask_latest}/{name}.")
    if "mask_bitpacked" in masks:
        errors.append("training subject_mask_runs must store dense masks_roi only; compact mask_bitpacked is analysis-only.")
    if "mask_rle" in masks:
        errors.append("training subject_mask_runs must store dense masks_roi only; compact mask_rle is analysis-only.")
    if _as_text(masks.attrs.get("mask_storage_format")) != TRAINING_MASK_STORAGE_FORMAT:
        errors.append(
            f"subject_mask_runs/{mask_latest} attr mask_storage_format must be "
            f"{TRAINING_MASK_STORAGE_FORMAT!r}."
        )
    if _as_text(masks.attrs.get("mask_storage_surface")) != TRAINING_MASK_STORAGE_SURFACE:
        errors.append(
            f"subject_mask_runs/{mask_latest} attr mask_storage_surface must be "
            f"{TRAINING_MASK_STORAGE_SURFACE!r}."
        )
    source_index = root["source_index"]
    required_source_arrays = (
        "source_dataset_idx",
        "source_frame_idx",
        "source_roi_idx",
        "label_origin_codes",
        "supervision_mode_codes",
        "source_dataset_id",
        "source_zarr_path",
        "source_stage_group",
        "source_run_name",
        "source_crop_run",
        "source_label_schema_id",
        "source_projection_mode",
        "source_mask_store_encoding",
        "source_mask_storage_surface",
    )
    for name in required_source_arrays:
        if name not in source_index:
            errors.append(f"missing required array source_index/{name}.")
    label_origin_codebook = _normalize_codebook_attr(source_index.attrs.get("label_origin_codebook"))
    if label_origin_codebook != LABEL_ORIGIN_CODES:
        errors.append(
            "source_index attr label_origin_codebook missing or does not match the stable subject-mask codebook."
        )
    supervision_mode_codebook = _normalize_codebook_attr(source_index.attrs.get("supervision_mode_codebook"))
    if supervision_mode_codebook != SUPERVISION_MODE_CODES:
        errors.append(
            "source_index attr supervision_mode_codebook missing or does not match the stable subject-mask codebook."
        )
    if errors:
        raise ValueError("Merged subject-mask zarr validation failed:\n- " + "\n- ".join(errors))

    # Images and masks are read whole, as before, but in row blocks so memory
    # stays bounded: every chunk is decoded, so a corrupt chunk is refused.
    roi = crop["roi_images"]
    for name, array in (("roi_images", roi), ("masks_roi", masks["masks_roi"])):
        block = max(1, int(array.chunks[0]) if getattr(array, "chunks", None) else 256)
        for start in range(0, int(array.shape[0]) if array.ndim else 0, block):
            try:
                np.asarray(array[start:start + block])
            except Exception as exc:  # noqa: BLE001 - any unreadable chunk refuses the export
                raise ValueError(
                    f"Merged subject-mask zarr validation failed:\n- {name} rows {start}.. cannot be read: {exc}"
                ) from exc
    bbox = np.asarray(crop["bbox_norm_coords"][:])
    crop_bbox = np.asarray(crop["crop_bbox_norm_coords"][:])
    frame_indices = np.asarray(crop["frame_indices"][:])
    detection_source = np.asarray(crop["detection_source"][:])
    masks_roi = masks["masks_roi"]
    target_valid = np.asarray(masks["target_valid_channels"][:], dtype=np.bool_)
    label_origin = np.asarray(source_index["label_origin_codes"][:], dtype=np.uint8)
    supervision_mode = np.asarray(source_index["supervision_mode_codes"][:], dtype=np.uint8)
    source_dataset_idx = np.asarray(source_index["source_dataset_idx"][:], dtype=np.int64)
    source_refined_row_ids = (
        np.asarray(source_index["source_refined_row_ids"][:])
        if "source_refined_row_ids" in source_index
        else None
    )
    source_detect_row_index = (
        np.asarray(source_index["source_detect_row_index"][:])
        if "source_detect_row_index" in source_index
        else None
    )

    if roi.ndim < 3:
        errors.append(f"roi_images must have shape (N, ...), got {tuple(roi.shape)}.")
    total_samples = int(roi.shape[0]) if roi.ndim >= 1 else 0
    if bbox.ndim != 2 or int(bbox.shape[0]) != total_samples or int(bbox.shape[1]) != 4:
        errors.append(f"bbox_norm_coords must have shape (N,4), got {tuple(bbox.shape)}.")
    if crop_bbox.ndim != 2 or int(crop_bbox.shape[0]) != total_samples or int(crop_bbox.shape[1]) != 4:
        errors.append(f"crop_bbox_norm_coords must have shape (N,4), got {tuple(crop_bbox.shape)}.")
    if masks_roi.ndim != 4 or int(masks_roi.shape[0]) != total_samples:
        errors.append(f"masks_roi must have shape (N,C,H,W), got {tuple(masks_roi.shape)}.")
    if target_valid.ndim != 2 or int(target_valid.shape[0]) != total_samples:
        errors.append(f"target_valid_channels must have shape (N,C), got {tuple(target_valid.shape)}.")
    if (
        target_valid.ndim == 2
        and masks_roi.ndim == 4
        and int(target_valid.shape[1]) != int(masks_roi.shape[1])
    ):
        errors.append(
            "masks_roi.shape[1] must equal target_valid_channels.shape[1] "
            f"({masks_roi.shape[1]} != {target_valid.shape[1]})."
        )
    if label_origin.shape != target_valid.shape:
        errors.append("label_origin_codes shape must match target_valid_channels.")
    elif not set(np.unique(label_origin).astype(int).tolist()).issubset(set(LABEL_ORIGIN_CODES.values())):
        errors.append("label_origin_codes contains values outside label_origin_codebook.")
    if supervision_mode.shape != target_valid.shape:
        errors.append("supervision_mode_codes shape must match target_valid_channels.")
    elif not set(np.unique(supervision_mode).astype(int).tolist()).issubset(set(SUPERVISION_MODE_CODES.values())):
        errors.append("supervision_mode_codes contains values outside supervision_mode_codebook.")

    if frame_indices.ndim != 1 or int(frame_indices.shape[0]) != total_samples:
        errors.append(f"frame_indices must be 1D length N, got {tuple(frame_indices.shape)}.")
    elif not np.array_equal(frame_indices.astype(np.int64, copy=False), np.arange(total_samples, dtype=np.int64)):
        errors.append("frame_indices must be local 0..N-1 indexing.")

    if detection_source.ndim != 1 or int(detection_source.shape[0]) != total_samples:
        errors.append("detection_source must be 1D length N.")
    if source_dataset_idx.ndim != 1 or int(source_dataset_idx.shape[0]) != total_samples:
        errors.append("source_dataset_idx must be 1D length N.")
    for opt_name, opt_arr in (
        ("source_refined_row_ids", source_refined_row_ids),
        ("source_detect_row_index", source_detect_row_index),
    ):
        if opt_arr is None:
            continue
        if opt_arr.ndim != 1 or int(opt_arr.shape[0]) != total_samples:
            errors.append(f"{opt_name} must be 1D length N.")
        elif not np.issubdtype(opt_arr.dtype, np.integer):
            errors.append(f"{opt_name} must be integer dtype.")

    source_count = int(source_index["source_dataset_id"].shape[0])
    for name in (
        "source_zarr_path",
        "source_stage_group",
        "source_run_name",
        "source_crop_run",
        "source_label_schema_id",
        "source_projection_mode",
        "source_mask_store_encoding",
        "source_mask_storage_surface",
    ):
        if name in source_index and int(source_index[name].shape[0]) != source_count:
            errors.append(
                f"source_index/{name} length must match source_index/source_dataset_id "
                f"({source_index[name].shape[0]} != {source_count})."
            )
    if source_dataset_idx.ndim == 1 and source_count > 0:
        if int(np.min(source_dataset_idx)) < 0 or int(np.max(source_dataset_idx)) >= source_count:
            errors.append("source_dataset_idx contains out-of-range values.")

    if np.any(~target_valid & (supervision_mode != 0)):
        errors.append("supervision_mode_codes must equal 0 where target_valid_channels is false.")
    if np.any(target_valid & (supervision_mode == 0)):
        errors.append("supervision_mode_codes must be non-zero where target_valid_channels is true.")

    training_export = root.attrs.get("training_export")
    if not isinstance(training_export, dict):
        errors.append("root attr training_export must be a dict.")
    else:
        label_schema_id = _as_text(training_export.get("label_schema_id"))
        if label_schema_id not in TARGET_SCHEMAS:
            errors.append("training_export.label_schema_id missing or invalid.")
        elif masks_roi.ndim == 4 and int(masks_roi.shape[1]) != int(len(TARGET_SCHEMAS[label_schema_id])):
            errors.append(
                "training_export.label_schema_id/masks_roi channel mismatch "
                f"({label_schema_id} => {len(TARGET_SCHEMAS[label_schema_id])} channels, got {masks_roi.shape[1]})."
            )
        mask_labels = training_export.get("mask_labels")
        if not isinstance(mask_labels, list) or len(mask_labels) != int(masks_roi.shape[1]):
            errors.append("training_export.mask_labels missing or invalid.")
        if _as_text(training_export.get("mask_storage_format")) != TRAINING_MASK_STORAGE_FORMAT:
            errors.append(
                f"training_export.mask_storage_format must be {TRAINING_MASK_STORAGE_FORMAT!r}."
            )
        if _as_text(training_export.get("mask_storage_surface")) != TRAINING_MASK_STORAGE_SURFACE:
            errors.append(
                f"training_export.mask_storage_surface must be {TRAINING_MASK_STORAGE_SURFACE!r}."
            )

        summary = training_export.get("channel_supervision_summary")
        if not isinstance(summary, dict):
            errors.append("training_export.channel_supervision_summary missing or invalid.")
        else:
            supervised_counts = summary.get("supervised_row_counts")
            if not isinstance(supervised_counts, dict):
                errors.append("channel_supervision_summary.supervised_row_counts missing or invalid.")
            else:
                for channel_idx, label in enumerate(mask_labels or []):
                    expected_count = int(np.sum(target_valid[:, channel_idx]))
                    actual_count = supervised_counts.get(str(label))
                    if actual_count is not None and int(actual_count) != expected_count:
                        errors.append(
                            f"supervised_row_counts mismatch for {label} ({actual_count} != {expected_count})."
                        )

    if expected_total_samples is not None and int(expected_total_samples) != total_samples:
        errors.append(f"total sample mismatch ({total_samples} != expected {int(expected_total_samples)}).")
    if expected_input_format is not None:
        expected_input = _normalize_input_format(expected_input_format)
        if expected_input == "rgb" and not (roi.ndim == 4 and int(roi.shape[-1]) == 3):
            errors.append("roi_images must be (N,H,W,3) for rgb input format.")
        if expected_input == "gray" and roi.ndim == 4 and int(roi.shape[-1]) == 3:
            errors.append("roi_images appears rgb but expected gray input format.")
    if expected_label_schema_id is not None:
        expected_schema = _normalize_label_schema(expected_label_schema_id)
        actual_schema = (
            _as_text(root.attrs.get("training_export", {}).get("label_schema_id"))
            if isinstance(root.attrs.get("training_export"), dict)
            else None
        )
        if expected_schema != actual_schema:
            errors.append(f"label schema mismatch ({actual_schema!r} != expected {expected_schema!r}).")

    splits = root["splits"]
    split_counts: Dict[str, int] = {}
    seen_indices: List[int] = []
    for name in ("train_indices", "val_indices", "test_indices"):
        arr = np.asarray(splits[name][:], dtype=np.int64)
        if arr.ndim != 1:
            errors.append(f"{name} must be 1D.")
        if arr.size > 0:
            if int(np.min(arr)) < 0 or int(np.max(arr)) >= total_samples:
                errors.append(f"{name} contains out-of-range indices.")
            if len(np.unique(arr)) != int(arr.shape[0]):
                errors.append(f"{name} contains duplicate indices.")
        split_counts[name.removesuffix("_indices")] = int(arr.shape[0])
        seen_indices.extend(int(v) for v in arr.tolist())
    if len(seen_indices) != len(set(seen_indices)):
        errors.append("split indices must be pairwise disjoint.")
    if len(seen_indices) != total_samples:
        errors.append("split indices must exactly cover all rows.")

    if errors:
        raise ValueError("Merged subject-mask zarr validation failed:\n- " + "\n- ".join(errors))

    summary = training_export.get("channel_supervision_summary") if isinstance(training_export, dict) else {}
    return {
        "total_samples": total_samples,
        "channels": int(masks_roi.shape[1]),
        "source_count": source_count,
        "split_counts": split_counts,
        "label_schema_id": (
            _as_text(training_export.get("label_schema_id"))
            if isinstance(training_export, dict)
            else None
        ),
        "coverage_class": summary.get("coverage_class") if isinstance(summary, dict) else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export merged subject-mask training zarr.")
    parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="One or more source zarr paths containing subject-mask source runs.",
    )
    parser.add_argument("out_zarr", type=Path, help="Output merged training zarr path.")
    parser.add_argument("--subject-run", type=str, help="Optional source run name to export from each source.")
    parser.add_argument(
        "--source-stage-group",
        choices=list(SUBJECT_STAGE_CHOICES),
        default="subject_mask_runs",
        help="Source stage group to export from each source.",
    )
    parser.add_argument("--crop-run", type=str, help="Optional crop_runs/<run> to use from each source.")
    parser.add_argument(
        "--subject-label-schema",
        default="auto",
        choices=list(LABEL_SCHEMA_CHOICES),
        help="Target subject-mask label schema for the merged dataset.",
    )
    parser.add_argument("--input-format", choices=["gray", "rgb"], help="Optional explicit input format.")
    parser.add_argument("--train-ratio", type=float, default=None, help="Training split ratio (default 0.8).")
    parser.add_argument("--val-ratio", type=float, default=None, help="Validation split ratio (default 0.2).")
    parser.add_argument("--test-ratio", type=float, default=None, help="Test split ratio (default 0.0).")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="Random seed for global split assignment (default 123).")
    parser.add_argument(
        "--split-strategy",
        choices=list(SPLIT_STRATEGY_CHOICES),
        default=SPLIT_STRATEGY_GLOBAL_RANDOM,
        help="global_random (default): rows split at random by the ratios; by_recording: every row of a "
        "recording goes to the split named for it with --test-recording/--val-recording, others to train.",
    )
    parser.add_argument("--test-recording", action="append", default=[],
                        help="With --split-strategy by_recording: a recording held out whole in test (repeatable).")
    parser.add_argument("--val-recording", action="append", default=[],
                        help="With --split-strategy by_recording: a recording put whole in val (repeatable).")
    parser.add_argument(
        "--record-source-selection",
        action="store_true",
        help="Record each source's palette.training_selection_sha256.v2 digest in the export and its "
        "receipt inside it (needs approved refined sources, an explicit --subject-label-schema, and "
        "--registry for stores with no dataset_id attribute, which is every per-recording store).",
    )
    parser.add_argument("--run-name", type=str, help="Optional merged run name.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output zarr.")
    parser.add_argument("--registry", type=Path, help="Optional registry SQLite path for merged-export registration.")
    parser.add_argument("--training-set-id", type=str, help="Optional training set identifier for registry linkage.")
    parser.add_argument("--training-set-name", type=str, help="Optional training set display name.")
    parser.add_argument(
        "--allow-unapproved-refined",
        action="store_true",
        help="Allow draft/QA export from refined_subject_masks_runs components without approved review state.",
    )
    args = parser.parse_args(argv)
    ratio_flags = [name for name in ("train_ratio", "val_ratio", "test_ratio", "split_seed")
                   if getattr(args, name) is not None]
    if args.split_strategy == SPLIT_STRATEGY_BY_RECORDING and ratio_flags:
        parser.error(f"--split-strategy by_recording does not use {ratio_flags}")

    source_specs = [
        SubjectMergeSourceSpec(
            source_zarr=source,
            subject_run=args.subject_run,
            crop_run=args.crop_run,
            stage_group=args.source_stage_group,
        )
        for source in args.sources
    ]
    summary = export_merged_subject_mask_training_zarr_from_sources(
        source_specs=source_specs,
        out_zarr=args.out_zarr,
        subject_label_schema=args.subject_label_schema,
        input_format=args.input_format,
        train_ratio=0.8 if args.train_ratio is None else args.train_ratio,
        val_ratio=0.2 if args.val_ratio is None else args.val_ratio,
        test_ratio=0.0 if args.test_ratio is None else args.test_ratio,
        split_seed=123 if args.split_seed is None else args.split_seed,
        run_name=args.run_name,
        overwrite=bool(args.overwrite),
        registry=args.registry,
        training_set_id=args.training_set_id,
        training_set_name=args.training_set_name,
        allow_unapproved_refined=bool(args.allow_unapproved_refined),
        split_strategy=args.split_strategy,
        test_recordings=list(args.test_recording),
        val_recordings=list(args.val_recording),
        record_source_selection=bool(args.record_source_selection),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
