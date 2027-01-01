"""What the merged subject-mask export read from each source, for ``source_run_digests``.

``fisheye.utils.export_subject_mask_training_zarr`` notes every source read
that feeds ``training_export["source_run_digests"]`` in one
:class:`MaskSourceReads` per source: the shared ``SourceReadLog`` (arrays as
read, paths looked for and absent, deciding attributes;
``fisheye.shared.training_export_source_digest``) with what only this
exporter needs:

- an attribute that decides the crop run decides the images as well as the
  boxes, so it is noted in both parts (``parts``);
- which mask surface was read, and the surfaces ``open_mask_store`` passed
  over to read it (:func:`note_mask_surface_choice`);
- the attributes the source's dataset id was resolved from
  (:func:`note_dataset_id_lookup`).

Every array is read whole and recorded whole (``rows="all"``), and no part
names ``selected_rows``. Every row of a source run is exported, except the
rows whose crop pixels have no named format in a crop run that names its rows
one by one (``training_export["rows_left_out_for_unnamed_pixels"]``): those
are read and digested with the rest and not written, so a later change to
one of them shows as a change of what was read. What decided them (the crop
run's attributes and per-row evidence, as the rule asked for them) is noted
in both parts: it decides the label rows and the image rows.

The masks are hashed as the copy reads them, block by block, through
``MaskStore.read_dense`` (``read="mask_store_dense"``: binarised uint8 in the
source run's own channel layout, before the projection to the target
schema); the crops as the copy reads them. :func:`mask_source_record` adds
the small label arrays noted in the log and builds the source's record.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import numpy as np

from fisheye.shared.training_export_source_digest import (
    NODE_MEMBERS,
    NODE_ROW_COUNT,
    NODE_ROW_SHAPE,
    READ_STRINGS,
    ROWS_ALL,
    SourceReadLog,
    SourceRowsHasher,
    build_source_record,
    is_string_array,
    run_reference_for_arrays,
    strings_as_bytes,
)
from fisheye.shared.type_conversions import normalize_attr as _as_text
from fisheye.shared.zarr_helpers import zarr_attrs_dict, zarr_child_group

LABELS = "labels"
IMAGES = "images"
BOTH_PARTS = (LABELS, IMAGES)
# The run attribute that names a mask run's crop run.
CROP_RUN_ATTR = "source_crop_run"
# The run attribute the approval gate reads.
REVIEW_STATUSES_ATTR = "component_review_statuses"


class MaskSourceReads(SourceReadLog):
    """The shared read log of one source store, opened at ``store_root`` (see the module)."""

    def __init__(self, source_store: Any, store_root: Any) -> None:
        super().__init__()
        self.source_store = str(source_store)
        self.store_root = store_root

    def take(self, path: Any, stored: Any) -> np.ndarray:
        """Note an array read whole and return it as read."""

        values = np.asarray(stored)
        self.note_array(path, values)
        return values

    def note_attributes(self, path: Any, attrs: Mapping[str, Any], names: Sequence[str], *,
                        parts: Sequence[str] = (LABELS,)) -> None:
        """``note_attribute`` for each of ``names`` in a node's attrs (already in memory), in each of ``parts``."""

        for name in names:
            present = name in attrs
            for part in parts:
                self.note_attribute(path, name, present, attrs.get(name) if present else None, part=part)

    def note_members(self, path: Any, names: Sequence[str], *, parts: Sequence[str] = (LABELS,)) -> None:
        """The child groups of ``path`` that were listed to choose from (``@members``)."""

        for part in parts:
            self.note_attribute(path, NODE_MEMBERS, True, sorted(str(name) for name in names), part=part)


def note_mask_surface_choice(reads: MaskSourceReads, run_path: str, run_group: Any, surface: str) -> None:
    """The surfaces ``open_mask_store(prefer="dense")`` passed over to read ``surface``.

    It reads ``masks_roi`` when there is one, else ``mask_bitpacked``, else
    ``mask_rle``. A surface that was not there is noted absent: once it is
    there, a re-export reads it. A ``mask_bitpacked`` that was there and
    refused (``mask_rle`` was read in its place) is noted by what the refusal
    was decided on: its ``logical_shape`` and the shape of ``masks_packed``.

    Nothing else the store reads to decode a surface is noted: the check
    re-reads the masks through the same reader, so an attribute that changes
    the decoded values, or makes the surface unreadable, shows there.
    """

    if surface == "masks_roi":
        return
    reads.note_absent(f"{run_path}/masks_roi")
    if surface == "mask_bitpacked":
        return
    bitpacked = zarr_child_group(run_group, "mask_bitpacked")
    if bitpacked is None:
        reads.note_absent(f"{run_path}/mask_bitpacked")
        return
    packed = bitpacked.get("masks_packed") if hasattr(bitpacked, "get") else None
    if packed is None or not hasattr(packed, "shape"):
        reads.note_absent(f"{run_path}/mask_bitpacked/masks_packed")
        return
    reads.note_attributes(f"{run_path}/mask_bitpacked", zarr_attrs_dict(bitpacked), ("logical_shape",))
    shape = [int(extent) for extent in packed.shape]
    packed_path = f"{run_path}/mask_bitpacked/masks_packed"
    reads.note_attribute(packed_path, NODE_ROW_COUNT, bool(shape), shape[0] if shape else None)
    reads.note_attribute(packed_path, NODE_ROW_SHAPE, True, shape[1:])


def note_dataset_id_lookup(reads: MaskSourceReads, store_root: Any) -> None:
    """The root attributes a source's dataset id is resolved from, as far as the lookup goes.

    Mirrors ``fisheye.shared.training_zarr_helpers.resolve_source_dataset_id``
    and ``fisheye.registry.db.resolve_dataset_id``: root ``dataset_id``; else
    root ``session_uuid``, then ``session_id``; else ``analysis_metadata``
    ``session_uuid``. What the lookup falls back to after that (a recording
    manifest beside the store, a hash of the path) and the registry are not
    in the source store and are not noted.
    """

    attrs = store_root.attrs
    reads.note_attributes("", attrs, ("dataset_id",))
    if _as_text(attrs.get("dataset_id")):
        return
    for name in ("session_uuid", "session_id"):
        reads.note_attributes("", attrs, (name,))
        if attrs.get(name):
            return
    analysis = store_root.get("analysis_metadata")
    if analysis is None:
        reads.note_absent("analysis_metadata")
    else:
        reads.note_attributes("analysis_metadata", analysis.attrs, ("session_uuid",))


def _run_of(path: str) -> str:
    """``<family>/<run>`` of an array path under a run."""

    return "/".join(str(path).strip("/").split("/")[:2])


def mask_source_record(
    *,
    source_index: int,
    dataset_id: str,
    reads: MaskSourceReads,
    labels: SourceRowsHasher,
    images: SourceRowsHasher,
    extra: Mapping[str, Any],
) -> Dict[str, Any]:
    """One source's entry of ``training_export.source_run_digests``.

    ``labels`` already holds the masks and ``images`` the crops, as the copy
    read them. The other label arrays the export read (``reads``) are added
    after the masks, in path order, each whole and in its stored dtype.
    ``label_runs`` names the mask run first, then the crop run when a label
    array came from it; ``image_runs`` names the crop run. The arrays kept in
    ``reads`` are let go once the record is built.
    """

    arrays = reads.arrays()
    for path in sorted(arrays):
        values = arrays[path]
        if is_string_array(values):
            labels.add(path, strings_as_bytes(values), rows=ROWS_ALL, read=READ_STRINGS)
        else:
            labels.add(path, values, rows=ROWS_ALL)
    label_paths = [entry["path"] for entry in labels.result()["arrays"]]
    image_paths = [entry["path"] for entry in images.result()["arrays"]]
    record = build_source_record(
        source_index=int(source_index),
        dataset_id=str(dataset_id),
        store_path=reads.source_store,
        label_runs=[
            run_reference_for_arrays(reads.store_root, run, label_paths)
            for run in dict.fromkeys(_run_of(path) for path in label_paths)
        ],
        image_runs=[
            run_reference_for_arrays(reads.store_root, run, image_paths)
            for run in dict.fromkeys(_run_of(path) for path in image_paths)
        ],
        labels=labels,
        images=images,
        reads=reads,
        extra=dict(extra),
    )
    reads.release_arrays()
    return record


__all__ = [
    "BOTH_PARTS",
    "CROP_RUN_ATTR",
    "IMAGES",
    "LABELS",
    "MaskSourceReads",
    "REVIEW_STATUSES_ATTR",
    "mask_source_record",
    "note_dataset_id_lookup",
    "note_mask_surface_choice",
]
