"""Digest of exactly what a training export read from one per-recording training store.

Schema ``palette.training_selection_sha256.v1``. A per-recording
``<recording>_training.zarr`` keeps changing after an export (labelling goes
on, seed runs are added), so a digest of the whole store does not say what a
model was trained on. This digest covers only the training selection:

- the dataset id;
- per ``refined_subject_masks_runs/<run>``, in the order given: the run id,
  its ``label_schema_id`` and ``mask_labels``, its ``source_crop_run``, and the
  selected rows (sorted, distinct);
- the selected rows of the run's ``masks_roi``, ``frame_indices`` and
  ``source_crop_row_ids``, of ``edit_applied`` and ``seed_valid`` when the run
  has them, and the crop run's ``roi_images`` at those rows'
  ``source_crop_row_ids``.

The store's path is not part of the digest (it is a locator, not content).
Bytes are hashed as stored, C order, in row blocks, each array preceded by
its name, dtype and selected shape. Like every byte digest it does not
survive a change of dtype; it does survive rechunking, because it hashes
array values, not chunk files.

:func:`training_selection_digest` reads only. An export step can call it at
export time and record the results in a receipt
(``palette.training_export_selection_receipt.v1``, :func:`build_selection_receipt`):
``{"schema", "export_tool", "created_at_utc", "selections": [{"dataset_id",
"store_path", "digest_schema_id", "tree_sha256", "file_count", "byte_count",
"coverage"}]}``, ``coverage`` being the digest's own header. Nothing writes
receipts yet.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.zarr_helpers import open_zarr_group_direct

TRAINING_SELECTION_DIGEST_SCHEMA_ID = "palette.training_selection_sha256.v1"
REQUIRED_RUN_ARRAYS = ("masks_roi", "frame_indices", "source_crop_row_ids")
OPTIONAL_RUN_ARRAYS = ("edit_applied", "seed_valid")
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


def training_selection_digest(
    store: Path | str,
    *,
    dataset_id: str,
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Digest of the selected rows of ``runs`` (``[{"refined_run": ..., "rows": [...]}]``).

    Returns ``digest_schema_id``, ``tree_sha256`` (the digest; named for the
    ``training_run_inputs`` column), ``file_count`` (arrays hashed),
    ``byte_count`` (array bytes hashed) and ``coverage`` (what was covered).
    """

    if not str(dataset_id).strip():
        raise TrainingSelectionDigestError("dataset_id is empty")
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
        missing = [name for name in REQUIRED_RUN_ARRAYS if name not in group]
        if missing:
            raise TrainingSelectionDigestError(f"refined_subject_masks_runs/{run} lacks {missing}")
        crop_run = str(group.attrs.get("source_crop_run") or "")
        if not crop_run or crop_run not in crop_parent or "roi_images" not in crop_parent[crop_run]:
            raise TrainingSelectionDigestError(f"run {run!r}: its crop run {crop_run!r} has no roi_images")
        rows = _rows(item.get("rows") or [], run=run, length=int(group["masks_roi"].shape[0]))
        arrays = [*REQUIRED_RUN_ARRAYS, *(name for name in OPTIONAL_RUN_ARRAYS if name in group)]
        header_runs.append({
            "refined_run": run,
            "label_schema_id": group.attrs.get("label_schema_id"),
            "mask_labels": [str(v) for v in group.attrs.get("mask_labels") or []],
            "source_crop_run": crop_run,
            "rows": rows,
            "arrays": [*arrays, f"crop_runs/{crop_run}/roi_images"],
        })
        plans.append((run, group, crop_parent[crop_run], rows, arrays))

    header = {"schema": TRAINING_SELECTION_DIGEST_SCHEMA_ID, "dataset_id": str(dataset_id), "runs": header_runs}
    digest = hashlib.sha256()
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\0")
    arrays_hashed = 0
    bytes_hashed = 0
    for run, group, crop, rows, arrays in plans:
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

SELECTION_RECEIPT_SCHEMA = "palette.training_export_selection_receipt.v1"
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
    """Refuse a receipt that is not a well-formed ``palette.training_export_selection_receipt.v1``."""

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
    "SELECTION_RECEIPT_SCHEMA",
    "build_selection_receipt",
    "receipt_selection",
    "validate_selection_receipt",
    "OPTIONAL_RUN_ARRAYS",
    "REQUIRED_RUN_ARRAYS",
    "TRAINING_SELECTION_DIGEST_SCHEMA_ID",
    "TrainingSelectionDigestError",
    "training_selection_digest",
]
