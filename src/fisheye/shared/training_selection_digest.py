"""Digest of exactly what a training export read from one per-recording training store.

Schema ``palette.training_selection_sha256.v2``. A per-recording
``<recording>_training.zarr`` keeps changing after an export (labelling goes
on, seed runs are added), so a digest of the whole store does not say what a
model was trained on. This digest covers the training selection and what
decides its supervision:

- the dataset id and the export's target label schema;
- per ``refined_subject_masks_runs/<run>``, in the order given: the run id,
  its ``label_schema_id`` and ``mask_labels``, its ``source_crop_run``, the
  review state of every component (``component_review_statuses[c].state``),
  the selected rows (sorted, distinct) and, when given, the rows of each split;
- the run's ``available_channels`` (whole), the selected rows of its
  ``masks_roi``, ``frame_indices`` and ``source_crop_row_ids``, of
  ``edit_applied`` and ``seed_valid`` when the run has them, of
  ``marked_absent`` when a selected row holds a true mark, and the crop
  run's ``roi_images`` at those rows' ``source_crop_row_ids``.

``marked_absent`` (2026-12-24, the explicit absent mark) is a member only
when one of the selected rows is marked, so the digest of a selection without
marks, with or without the array, is byte for byte what it was before the
mark existed, and any change of a mark changes the digest. That is why this
is still v2: no digest that could have been written before changes.

v2 replaced v1 on 2026-12-23 (review finding S5): v1 left out
``available_channels``, the target schema, the splits and the review states,
each of which changes supervision without changing the v1 digest. Nothing
outside tests ever wrote a v1 digest or receipt, so v1 is not kept readable.

The store's path is not part of the digest (it is a locator, not content).
Bytes are hashed as stored, C order, in row blocks, each array preceded by
its name, dtype and selected shape. Like every byte digest it does not
survive a change of dtype; it does survive rechunking, because it hashes
array values, not chunk files.

:func:`training_selection_digest` reads only. An export step can call it at
export time and record the results in a receipt
(``palette.training_export_selection_receipt.v2``, :func:`build_selection_receipt`):
``{"schema", "export_tool", "created_at_utc", "selections": [{"dataset_id",
"store_path", "digest_schema_id", "tree_sha256", "file_count", "byte_count",
"coverage"}]}``, ``coverage`` being the digest's own header.
``export_subject_mask_training_zarr`` with ``record_source_selection`` writes
one at ``<export>/training_export_selection_receipt.json``
(:data:`SELECTION_RECEIPT_FILENAME`) and the same selections in
``training_export.source_training_selection_digests``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.zarr_helpers import open_zarr_group_direct

TRAINING_SELECTION_DIGEST_SCHEMA_ID = "palette.training_selection_sha256.v2"
REQUIRED_RUN_ARRAYS = ("masks_roi", "frame_indices", "source_crop_row_ids")
# Hashed whole, not by row: which channels are supervised at all.
RUN_CHANNEL_ARRAY = "available_channels"
OPTIONAL_RUN_ARRAYS = ("edit_applied", "seed_valid")
# A member only when a selected row holds a true mark (see the module docstring).
MARKED_ABSENT_RUN_ARRAY = "marked_absent"
_ROW_BLOCK = 64


class TrainingSelectionDigestError(ValueError):
    """The selection cannot be digested as asked."""


def _rows(raw: Sequence[int], *, run: str, length: int) -> list[int]:
    rows = sorted({int(item) for item in raw})
    if not rows:
        raise TrainingSelectionDigestError(f"run {run!r}: the row selection is empty")
    if len(rows) != len(list(raw)):
        raise TrainingSelectionDigestError(f"run {run!r}: the row selection repeats a row")
    if rows[0] < 0 or rows[-1] >= length:
        raise TrainingSelectionDigestError(f"run {run!r}: rows must lie in [0, {length})")
    return rows


def _hash_rows(digest: Any, name: str, array: Any, rows: Sequence[int]) -> int:
    selected_shape = [len(rows), *(int(v) for v in array.shape[1:])]
    digest.update(name.encode("utf-8") + b"\0")
    digest.update(np.dtype(array.dtype).str.encode("ascii") + b"\0")
    digest.update(json.dumps(selected_shape).encode("ascii") + b"\0")
    hashed = 0
    for start in range(0, len(rows), _ROW_BLOCK):
        block = np.ascontiguousarray(np.asarray(array.get_orthogonal_selection(
            (np.asarray(rows[start:start + _ROW_BLOCK], dtype=np.int64),))))
        data = block.tobytes(order="C")
        digest.update(data)
        hashed += len(data)
    return hashed


def _splits(raw: Any, *, run: str, rows: Sequence[int]) -> dict[str, list[int]] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or not raw:
        raise TrainingSelectionDigestError(f"run {run!r}: splits must name at least one split")
    selected = set(rows)
    seen: set[int] = set()
    result: dict[str, list[int]] = {}
    for name in sorted(raw):
        members = sorted({int(item) for item in raw[name] or []})
        if len(members) != len(list(raw[name] or [])):
            raise TrainingSelectionDigestError(f"run {run!r}: split {name!r} repeats a row")
        if not set(members) <= selected:
            raise TrainingSelectionDigestError(f"run {run!r}: split {name!r} names rows outside the selection")
        if seen & set(members):
            raise TrainingSelectionDigestError(f"run {run!r}: a row is in two splits")
        seen |= set(members)
        result[str(name)] = members
    if seen != selected:
        raise TrainingSelectionDigestError(f"run {run!r}: the splits do not cover the selected rows")
    return result


def _review_states(group: Any, labels: Sequence[str]) -> dict[str, str]:
    reviews = group.attrs.get("component_review_statuses")
    reviews = reviews if isinstance(reviews, Mapping) else {}
    states: dict[str, str] = {}
    for label in labels:
        payload = reviews.get(label)
        states[str(label)] = (
            str(payload.get("state") or "").strip().lower() if isinstance(payload, Mapping) else ""
        )
    return states


def training_selection_digest(
    store: Path | str,
    *,
    dataset_id: str,
    runs: Sequence[Mapping[str, Any]],
    target_label_schema_id: str,
) -> dict[str, Any]:
    """Digest of the selected rows of ``runs`` (``[{"refined_run", "rows", "splits"?}]``).

    ``target_label_schema_id`` is the export's target schema. ``splits``, when
    given for a run, maps each split name to its rows and must partition the
    selected rows.

    Returns ``digest_schema_id``, ``tree_sha256`` (the digest; named for the
    ``training_run_inputs`` column), ``file_count`` (arrays hashed),
    ``byte_count`` (array bytes hashed) and ``coverage`` (what was covered).
    """

    if not str(dataset_id).strip():
        raise TrainingSelectionDigestError("dataset_id is empty")
    if not str(target_label_schema_id or "").strip():
        raise TrainingSelectionDigestError("target_label_schema_id is empty")
    if not runs:
        raise TrainingSelectionDigestError("name at least one refined run")
    root = open_zarr_group_direct(Path(store), mode="r")
    try:
        refined_parent = root["refined_subject_masks_runs"]
        crop_parent = root["crop_runs"]
    except KeyError as exc:
        raise TrainingSelectionDigestError(f"store lacks {exc}") from None
    header_runs: list[dict[str, Any]] = []
    plans: list[tuple[str, Any, Any, list[int], list[str]]] = []
    for item in runs:
        run = str(item.get("refined_run") or "")
        if not run or any(run == entry["refined_run"] for entry in header_runs):
            raise TrainingSelectionDigestError(f"refined run {run!r} is empty or named twice")
        if run not in refined_parent:
            raise TrainingSelectionDigestError(f"refined_subject_masks_runs/{run} is absent")
        group = refined_parent[run]
        missing = [name for name in (*REQUIRED_RUN_ARRAYS, RUN_CHANNEL_ARRAY) if name not in group]
        if missing:
            raise TrainingSelectionDigestError(f"refined_subject_masks_runs/{run} lacks {missing}")
        crop_run = str(group.attrs.get("source_crop_run") or "")
        if not crop_run or crop_run not in crop_parent or "roi_images" not in crop_parent[crop_run]:
            raise TrainingSelectionDigestError(f"run {run!r}: its crop run {crop_run!r} has no roi_images")
        rows = _rows(item.get("rows") or [], run=run, length=int(group["masks_roi"].shape[0]))
        arrays = [*REQUIRED_RUN_ARRAYS, *(name for name in OPTIONAL_RUN_ARRAYS if name in group)]
        if MARKED_ABSENT_RUN_ARRAY in group and bool(np.any(np.asarray(
                group[MARKED_ABSENT_RUN_ARRAY].get_orthogonal_selection((np.asarray(rows, dtype=np.int64),))))):
            arrays.append(MARKED_ABSENT_RUN_ARRAY)
        labels = [str(v) for v in group.attrs.get("mask_labels") or []]
        entry: dict[str, Any] = {
            "refined_run": run,
            "label_schema_id": group.attrs.get("label_schema_id"),
            "mask_labels": labels,
            "source_crop_run": crop_run,
            "review_states": _review_states(group, labels),
            "rows": rows,
            "arrays": [RUN_CHANNEL_ARRAY, *arrays, f"crop_runs/{crop_run}/roi_images"],
        }
        splits = _splits(item.get("splits"), run=run, rows=rows)
        if splits is not None:
            entry["splits"] = splits
        header_runs.append(entry)
        plans.append((run, group, crop_parent[crop_run], rows, arrays))

    header = {"schema": TRAINING_SELECTION_DIGEST_SCHEMA_ID, "dataset_id": str(dataset_id),
              "target_label_schema_id": str(target_label_schema_id), "runs": header_runs}
    digest = hashlib.sha256()
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\0")
    arrays_hashed = 0
    bytes_hashed = 0
    for run, group, crop, rows, arrays in plans:
        channels = group[RUN_CHANNEL_ARRAY]
        bytes_hashed += _hash_rows(digest, f"{run}/{RUN_CHANNEL_ARRAY}", channels,
                                   list(range(int(channels.shape[0]))))
        arrays_hashed += 1
        for name in arrays:
            bytes_hashed += _hash_rows(digest, f"{run}/{name}", group[name], rows)
            arrays_hashed += 1
        crop_rows = [int(v) for v in np.asarray(group["source_crop_row_ids"].get_orthogonal_selection(
            (np.asarray(rows, dtype=np.int64),))).reshape(-1)]
        if len(crop_rows) != len(rows) or min(crop_rows) < 0 or max(crop_rows) >= int(crop["roi_images"].shape[0]):
            raise TrainingSelectionDigestError(f"run {run!r}: source_crop_row_ids point outside its crop run")
        bytes_hashed += _hash_rows(digest, f"{run}/roi_images", crop["roi_images"], crop_rows)
        arrays_hashed += 1
    return {
        "digest_schema_id": TRAINING_SELECTION_DIGEST_SCHEMA_ID,
        "tree_sha256": digest.hexdigest(),
        "file_count": arrays_hashed,
        "byte_count": bytes_hashed,
        "coverage": header,
    }


# ---------------------------------------------------------------------------
# the export receipt

SELECTION_RECEIPT_SCHEMA = "palette.training_export_selection_receipt.v2"
# Where ``export_subject_mask_training_zarr --record-source-selection`` writes
# its receipt: a fixed file inside the export, so the export's tree digest
# covers it and a reader finds it from the export alone.
SELECTION_RECEIPT_FILENAME = "training_export_selection_receipt.json"
# The ``training_export`` attribute holding the receipt's selections.
EXPORT_SOURCE_DIGESTS_KEY = "source_training_selection_digests"
_SELECTION_KEYS = ("dataset_id", "store_path", "digest_schema_id", "tree_sha256", "file_count",
                   "byte_count", "coverage")


def build_selection_receipt(
    selections: Sequence[Mapping[str, Any]], *, export_tool: str, created_at_utc: str
) -> dict[str, Any]:
    """The receipt an export writes beside its output: one selection digest per source store.

    Each selection is ``{"dataset_id", "store_path", **training_selection_digest(...)}``.
    """

    receipt = {
        "schema": SELECTION_RECEIPT_SCHEMA,
        "export_tool": str(export_tool),
        "created_at_utc": str(created_at_utc),
        "selections": [{key: selection[key] for key in _SELECTION_KEYS} for selection in selections],
    }
    validate_selection_receipt(receipt)
    return receipt


def validate_selection_receipt(receipt: Any) -> dict[str, Any]:
    """Refuse a receipt that is not a well-formed ``SELECTION_RECEIPT_SCHEMA`` receipt."""

    if not isinstance(receipt, Mapping) or receipt.get("schema") != SELECTION_RECEIPT_SCHEMA:
        raise TrainingSelectionDigestError(f"receipt schema must be {SELECTION_RECEIPT_SCHEMA!r}")
    if set(receipt) != {"schema", "export_tool", "created_at_utc", "selections"}:
        raise TrainingSelectionDigestError("receipt has unexpected or missing keys")
    selections = receipt["selections"]
    if not isinstance(selections, list) or not selections:
        raise TrainingSelectionDigestError("receipt names no selections")
    seen: set[str] = set()
    for selection in selections:
        if not isinstance(selection, Mapping) or set(selection) != set(_SELECTION_KEYS):
            raise TrainingSelectionDigestError(f"a receipt selection must have exactly {list(_SELECTION_KEYS)}")
        if selection["digest_schema_id"] != TRAINING_SELECTION_DIGEST_SCHEMA_ID:
            raise TrainingSelectionDigestError("a receipt selection must be a training-selection digest")
        coverage = selection["coverage"]
        if not isinstance(coverage, Mapping) or coverage.get("dataset_id") != selection["dataset_id"]:
            raise TrainingSelectionDigestError("a receipt selection's coverage names another dataset")
        if selection["dataset_id"] in seen:
            raise TrainingSelectionDigestError(f"receipt names dataset {selection['dataset_id']!r} twice")
        seen.add(selection["dataset_id"])
    return dict(receipt)


def receipt_selection(receipt: Mapping[str, Any], dataset_id: str) -> Mapping[str, Any] | None:
    """The receipt's selection for ``dataset_id``, or None."""

    for selection in receipt["selections"]:
        if selection["dataset_id"] == dataset_id:
            return selection
    return None


__all__ = [
    "EXPORT_SOURCE_DIGESTS_KEY",
    "SELECTION_RECEIPT_FILENAME",
    "SELECTION_RECEIPT_SCHEMA",
    "build_selection_receipt",
    "receipt_selection",
    "validate_selection_receipt",
    "MARKED_ABSENT_RUN_ARRAY",
    "OPTIONAL_RUN_ARRAYS",
    "REQUIRED_RUN_ARRAYS",
    "RUN_CHANNEL_ARRAY",
    "TRAINING_SELECTION_DIGEST_SCHEMA_ID",
    "TrainingSelectionDigestError",
    "training_selection_digest",
]
