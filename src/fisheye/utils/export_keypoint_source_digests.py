"""What the merged keypoint export read from each source, for ``source_run_digests``.

``fisheye.utils.export_keypoint_training_zarr`` notes every source read that
feeds ``training_export["source_run_digests"]`` in one
:class:`KeypointSourceReads` per source: the shared
``SourceReadLog`` (arrays as read, paths looked for and absent, deciding
attributes; ``fisheye.shared.training_export_source_digest``) with the six
things only this exporter needs:

- which arrays are per crop row. Those are hashed at the rows exported
  (``rows="selected"``); the arrays that decide the rows (the success or
  usable array, the reason column of the box-only policy,
  ``keypoint_visibility``), lookup tables and arrays set aside are hashed
  whole. A per-row array whose row axis is not the crop rows (a box array
  gathered through ``source_detect_row_index``) is hashed whole too, because
  ``selected_rows`` names crop rows;
- which array is the keypoint array (hashed first; the rest in path order);
- the first read of an array is the one kept. The row gate reads the deciding
  array at discovery and the copy reads it again without comparing; when the
  second read gave other values the record says so
  (``arrays_reread_with_other_values``);
- which store a path is in: the source store, or the annotation store of a
  source whose labels are kept apart (``"store": "annotation"``).
- for the legacy kind, on a crop run of the acquisition-hybrid provider: what
  the rule for rows without a named pixel format read of the crop run (its
  attributes as asked for, in both parts; ``pixel_source_codes`` and the row
  evidence arrays, whole, among the label arrays). The rows it excludes are
  not exported and so not among the selected rows. Any other crop run is
  asked only for ``training_materialization_provider``, which is among
  ``CROP_PIXEL_CONTRACT_ATTRS`` already;
- the mask-derivation check the legacy kind ran before exporting: its status,
  the run it ran on and the attributes of that run it resolved on
  (:meth:`KeypointSourceReads.note_mask_derivation`), so that
  ``fisheye.utils.check_training_export_source_digests`` can run it again.

:func:`keypoint_source_record` turns the log into the source's record.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from fisheye.shared.training_export_source_digest import (
    ANNOTATION_STORE_PATH_KEY,
    ARRAYS_REREAD_KEY,
    NODE_MEMBERS,
    READ_STRINGS,
    ROWS_ALL,
    ROWS_SELECTED,
    STORE_ANNOTATION,
    STORE_KEY,
    SourceReadLog,
    SourceRowsHasher,
    build_source_record,
    is_string_array,
    run_reference_for_arrays,
    source_uses_annotation_store,
    strings_as_bytes,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.training.mask_derivation_currency import NOT_APPLICABLE

EXPORT_TOOL = "fisheye.utils.export_keypoint_training_zarr"
LABELS = "labels"
IMAGES = "images"
SELECTED_ROWS = {
    "export_array": "source_index/source_roi_idx",
    "source_member_array": "source_index/source_dataset_idx",
}

# Source attributes that decide what is exported, by the code that reads them.
# _resolve_roi_pixel_contract (images are interpreted under this contract). For a
# crop run of the acquisition-hybrid provider it asks
# authoritative_crop_roi_pixel_contract, which reads further evidence of the run
# (its strict contract and per-row pixel-source codes). That evidence is not
# listed here: the legacy kind then also asks which rows have no named pixel
# format (crop_run_rows_excluded_for_unnamed_pixels), and that reader notes
# everything it reads of the run itself, which includes all of it.
CROP_PIXEL_CONTRACT_ATTRS = (
    "roi_pixel_contract",
    "roi_pixel_contract_name",
    "training_materialization_provider",
    "training_crop_materialization_binding",
    "source_pixels",
    "roi_pixel_provider",
)
# _keypoint_schema_attrs and the fisheye.shared.pose_schema resolvers:
ANNOTATION_SCHEMA_ATTRS = (
    "keypoint_labels",
    "pose_schema",
    "skeleton_id",
    "kpt_shape",
    "keypoint_skeleton",
    "source_bindings",
    "pose_model_schema_binding",
)
# _resolve_refined_source_keypoint_run (which raw run a refined run is bound to):
REFINED_BINDING_ATTRS = ("source_keypoints_run", "source_keypoint_run", "source_bindings")
# _resolve_row_gate_selection orders bound refined runs by the first of these:
REFINED_ORDER_ATTRS = ("created_utc", "timestamp_utc")
# check_mask_derivation (fisheye.training.mask_derivation_currency), on the run it is
# given: ``schema_id`` says whether the run is a mask-derived version at all; for one
# that is, the other two name its head source, its sealed derivation masks and the
# editable mask runs those are compared with. The masks themselves and a mask
# re-approval record are not recorded: the check command runs the check again.
MASK_DERIVATION_RUN_ATTRS = ("schema_id",)
MASK_DERIVATION_VERSION_ATTRS = ("schema_id", "source_bindings", "source_subject_mask_run")
# The record keys of that check, as the legacy kind writes them. The store key is
# written only for a checked run in the annotation store.
MASK_DERIVATION_STATUS_KEY = "mask_derivation_status"
MASK_DERIVATION_CHECKED_RUN_KEY = "mask_derivation_checked_run"
MASK_DERIVATION_CHECKED_RUN_STORE_KEY = "mask_derivation_checked_run_store"
# Read by both materialized inspectors and, for the skeleton edges, by discovery:
_MATERIALIZED_COMMON_ATTRS = (
    "schema_id",
    "schema_version",
    "crop_storage_mode",
    "stage_selector_eligible",
    "roi_size",
    "pose_schema",
    "source_bindings",
    "keypoint_skeleton",
    "skeleton_id",
)
# inspect_materialized_pose_crop_source reads these besides (the pinned content digests):
MATERIALIZED_RUN_ATTRS = (
    *_MATERIALIZED_COMMON_ATTRS,
    "pixel_sha256",
    "keypoints_roi_sha256",
    "keypoint_visibility_sha256",
)
# inspect_recovered_pose_crop_source reads these besides:
RECOVERED_RUN_ATTRS = (
    *_MATERIALIZED_COMMON_ATTRS,
    "sensor_pixel_origin_available",
    "source_coordinate_system",
    "source_roi_size",
    "array_sha256",
    "crop_recipe",
)


def _relative(path: Any) -> str:
    return str(path).strip("/")


def _same_values(first: np.ndarray, second: np.ndarray) -> bool:
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    if first.dtype.hasobject or first.dtype.kind == "T":
        return first.tolist() == second.tolist()
    return np.ascontiguousarray(first).tobytes() == np.ascontiguousarray(second).tobytes()


def mask_derivation_attribute_names(status: Any) -> Tuple[str, ...]:
    """The attributes of the checked run the mask-derivation check resolved on to answer ``status``."""

    if str(status) == NOT_APPLICABLE:
        return MASK_DERIVATION_RUN_ATTRS
    return MASK_DERIVATION_VERSION_ATTRS


class KeypointSourceReads(SourceReadLog):
    """The shared read log of one source, with what only the keypoint export needs (see the module)."""

    def __init__(self, source_store: Any) -> None:
        super().__init__()
        self.source_store = os.path.abspath(str(source_store))
        self.annotation_store_path: Optional[str] = None
        self.keypoints: Optional[Tuple[Optional[str], str]] = None
        self.reread: List[Tuple[Optional[str], str]] = []
        self.extra: Dict[str, Any] = {}
        self._per_row: set[Tuple[Optional[str], str]] = set()

    def store_of(self, store_path: Any) -> Optional[str]:
        """``None`` for the source store; ``STORE_ANNOTATION`` for the one other store a source may read."""

        resolved = os.path.abspath(str(store_path))
        if resolved == self.source_store:
            return None
        if self.annotation_store_path not in (None, resolved):
            raise ValueError(
                f"a source reads at most one store beside its own: {self.annotation_store_path}, {resolved}"
            )
        self.annotation_store_path = resolved
        return STORE_ANNOTATION

    def note_array(self, path: Any, stored: Any, *, store: Optional[str] = None) -> None:
        """Keep the first read of an array; a later read with other values is remembered as a reread."""

        key = (store, _relative(path))
        earlier = self.arrays(store).get(key[1])
        if earlier is None:
            super().note_array(path, stored, store=store)
        elif not _same_values(earlier, np.asarray(stored)) and key not in self.reread:
            self.reread.append(key)

    def take(self, path: Any, stored: Any, *, store: Optional[str] = None, per_row: bool = False,
             keypoints: bool = False) -> np.ndarray:
        """Note an array read whole and return it as read.

        ``per_row`` says its rows are crop rows, so it is hashed at the rows
        exported; ``keypoints`` marks the keypoint array, which is hashed first.
        """

        values = np.asarray(stored)
        self.note_array(path, values, store=store)
        if per_row:
            self.mark_per_row(path, store=store)
        if keypoints:
            self.keypoints = (store, _relative(path))
        return values

    def mark_per_row(self, path: Any, *, store: Optional[str] = None) -> None:
        self._per_row.add((store, _relative(path)))

    def is_per_row(self, path: str, store: Optional[str]) -> bool:
        return (store, path) in self._per_row

    def note_attributes(self, path: Any, attrs: Mapping[str, Any], names: Sequence[str], *,
                        part: str = LABELS, store: Optional[str] = None) -> None:
        """``note_attribute`` for each of ``names`` in a group's attrs (already in memory)."""

        for name in names:
            present = name in attrs
            self.note_attribute(path, name, present, attrs.get(name) if present else None, part=part, store=store)

    def note_members(self, path: Any, names: Sequence[str], *, store: Optional[str] = None) -> None:
        """The child groups of ``path`` that were listed to choose from (``@members``)."""

        self.note_attribute(path, NODE_MEMBERS, True, sorted(str(name) for name in names), store=store)

    def note_mask_derivation(self, run_path: Any, attrs: Mapping[str, Any], status: Any, *,
                             store: Optional[str] = None) -> None:
        """The mask-derivation check as the export ran it on the run at ``run_path``.

        Records its status, the run, the store when that is the annotation
        store, and the attributes of the run the check resolved on
        (``MASK_DERIVATION_RUN_ATTRS``, or ``MASK_DERIVATION_VERSION_ATTRS``
        for a mask-derived version), each with its presence.
        """

        status_text = str(status)
        self.extra[MASK_DERIVATION_STATUS_KEY] = status_text
        self.extra[MASK_DERIVATION_CHECKED_RUN_KEY] = _relative(run_path)
        if store is not None:
            self.extra[MASK_DERIVATION_CHECKED_RUN_STORE_KEY] = store
        self.note_attributes(run_path, attrs, mask_derivation_attribute_names(status_text), store=store)


class _StoreRuns:
    """The run groups of a source store, each opened at its own path as the exporter opens them."""

    def __init__(self, store: str) -> None:
        self._store = Path(store)

    def __getitem__(self, path: str) -> Any:
        return open_zarr_group_direct(self._store / str(path), mode="r")


def _run_of(path: str) -> Optional[str]:
    """``<family>/<run>`` that holds an array, or ``None`` for an array outside a run (``raw_video``)."""

    run = path.rpartition("/")[0]
    return run if "/" in run else None


def keypoint_source_record(
    *,
    source_index: int,
    dataset_id: str,
    reads: KeypointSourceReads,
    images: SourceRowsHasher,
    selected: np.ndarray,
    source_row_count: int,
    extra: Mapping[str, Any],
) -> Dict[str, Any]:
    """One source's entry of ``training_export.source_run_digests``.

    ``reads`` holds the label arrays as read, with what was absent and the
    attributes read; ``images`` holds the crops as the copy read them.
    ``selected`` are the crop rows exported, in export order
    (``source_index/source_roi_idx``). The arrays kept in ``reads`` are let go
    once the record is built.
    """

    def order(key: Tuple[Optional[str], str]) -> Tuple[bool, str, str]:
        return (key != reads.keypoints, key[1], key[0] or "")

    def store_path(store: Optional[str]) -> str:
        if store is None:
            return reads.source_store
        if reads.annotation_store_path is None:
            raise ValueError("an array was noted in the annotation store, which was never named (store_of)")
        return reads.annotation_store_path

    arrays = {
        (store, path): values
        for store in (None, STORE_ANNOTATION)
        for path, values in reads.arrays(store).items()
    }
    rows = np.asarray(selected, dtype=np.int64)
    labels = SourceRowsHasher(LABELS)
    hashed = sorted(arrays, key=order)
    for store, path in hashed:
        values = arrays[(store, path)]
        if is_string_array(values):
            labels.add(path, strings_as_bytes(values), rows=ROWS_ALL, read=READ_STRINGS, store=store)
        elif (reads.is_per_row(path, store) and values.ndim >= 1
              and int(values.shape[0]) == int(source_row_count)):
            labels.add(path, values[rows], rows=ROWS_SELECTED, store=store)
        else:
            labels.add(path, values, rows=ROWS_ALL, store=store)

    # The run of the keypoint array first, then every other run a label array was read from.
    label_runs: List[Dict[str, Any]] = []
    seen: set[Tuple[Optional[str], str]] = set()
    for store, path in hashed:
        run = _run_of(path)
        if run is None or (store, run) in seen:
            continue
        seen.add((store, run))
        label_runs.append(
            run_reference_for_arrays(
                _StoreRuns(store_path(store)), run,
                [other for other_store, other in hashed if other_store == store],
                store=store,
            )
        )
    image_paths = [entry["path"] for entry in images.result()["arrays"]]
    image_runs = [
        run_reference_for_arrays(_StoreRuns(reads.source_store), run, image_paths)
        for run in dict.fromkeys(_run_of(path) for path in image_paths)
        if run is not None
    ]
    record_extra = {**extra, **reads.extra}
    if reads.reread:
        record_extra[ARRAYS_REREAD_KEY] = [
            {"path": path, **({STORE_KEY: store} if store else {})} for store, path in reads.reread
        ]
    record = build_source_record(
        source_index=int(source_index),
        dataset_id=str(dataset_id),
        store_path=reads.source_store,
        label_runs=label_runs,
        image_runs=image_runs,
        labels=labels,
        images=images,
        labels_selected_rows=SELECTED_ROWS,
        images_selected_rows=SELECTED_ROWS,
        reads=reads,
        extra=record_extra,
        annotation_store_path=reads.annotation_store_path,
    )
    # A store that was named and from which nothing was recorded is not part of the record.
    if ANNOTATION_STORE_PATH_KEY in record and not source_uses_annotation_store(record):
        del record[ANNOTATION_STORE_PATH_KEY]
    reads.release_arrays()
    return record


__all__ = [
    "ANNOTATION_SCHEMA_ATTRS",
    "CROP_PIXEL_CONTRACT_ATTRS",
    "EXPORT_TOOL",
    "IMAGES",
    "KeypointSourceReads",
    "LABELS",
    "MASK_DERIVATION_CHECKED_RUN_KEY",
    "MASK_DERIVATION_CHECKED_RUN_STORE_KEY",
    "MASK_DERIVATION_RUN_ATTRS",
    "MASK_DERIVATION_STATUS_KEY",
    "MASK_DERIVATION_VERSION_ATTRS",
    "MATERIALIZED_RUN_ATTRS",
    "RECOVERED_RUN_ATTRS",
    "REFINED_BINDING_ATTRS",
    "REFINED_ORDER_ATTRS",
    "SELECTED_ROWS",
    "keypoint_source_record",
    "mask_derivation_attribute_names",
]
