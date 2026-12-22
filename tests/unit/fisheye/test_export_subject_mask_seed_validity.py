"""Seed validity in the subject-mask training export.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md, "An empty seed must
never become a trained absent".

The first block pins what the export writes today for sources that carry no
seed validity; those digests were captured on the export code before seed
validity existed and must not change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.utils.export_subject_mask_training_zarr import (
    export_merged_subject_mask_training_zarr,
    validate_merged_subject_mask_training_zarr,
)
from tests.unit.fisheye.test_export_subject_mask_training_zarr import (
    _write_refined_subject_source,
    _write_source_subject_zarr,
)

# Arrays whose bytes define what a training run sees.
_EXPORT_ARRAYS = (
    "subject_mask_runs/{run}/masks_roi",
    "subject_mask_runs/{run}/target_valid_channels",
    "crop_runs/{run}/roi_images",
    "crop_runs/{run}/frame_indices",
    "crop_runs/{run}/detection_source",
    "splits/train_indices",
    "splits/val_indices",
    "splits/test_indices",
    "source_index/source_dataset_idx",
    "source_index/source_frame_idx",
    "source_index/source_roi_idx",
    "source_index/source_refined_row_ids",
    "source_index/source_detect_row_index",
    "source_index/label_origin_codes",
    "source_index/supervision_mode_codes",
)
_EXPORT_ATTRS = (
    "label_schema_id", "mask_labels", "valid_channel_counts", "positive_channel_counts",
    "dense_channel_counts", "explicit_negative_channel_counts", "projection_summary",
)


def export_digest(out_path: Path, run: str = "export_run") -> str:
    root = zarr.open_group(str(out_path), mode="r", use_consolidated=False)
    digest = hashlib.sha256()
    for template in _EXPORT_ARRAYS:
        name = template.format(run=run)
        array = np.ascontiguousarray(np.asarray(root[name][:]))
        digest.update(name.encode() + b"\0" + array.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(array.shape)).encode() + b"\0" + array.tobytes())
    attrs = dict(root[f"subject_mask_runs/{run}"].attrs)
    summary = root.attrs["training_export"]["channel_supervision_summary"]
    document = {key: attrs.get(key) for key in _EXPORT_ATTRS}
    document["channel_supervision_summary"] = summary
    digest.update(json.dumps(document, sort_keys=True).encode())
    return digest.hexdigest()


def _export(source: Path, out: Path, **kwargs) -> dict:
    return export_merged_subject_mask_training_zarr(
        source, out, run_name="export_run", overwrite=True, **kwargs
    )


# --- preservation: sources without seed validity export exactly as before -------

# Captured on the export code at 80dd31a33 (origin/main), before seed validity.
PRESERVED = {
    "raw_lr_to_lr": "04b131864217ff166eea8e2d1cf40b05c17c255b381fb8a7d61921d6b21a61c1",
    "refined_lr_to_lr": "cbfe7e1adf736c857568d000fd3a245fb3f45946d1e173cef796628f5cef45d7",
    "refined_lr_to_union": "cdb66ef665401d21913f5e12c1a6bea216b58fb8c8c8f85c4355179b3bf8881f",
}


def _preserved_case(tmp_path: Path, case: str) -> Path:
    source = tmp_path / "source.zarr"
    out = tmp_path / "out.zarr"
    if case == "raw_lr_to_lr":
        _write_source_subject_zarr(source, dataset_id="ds_a", session_uuid="ds_a")
        _export(source, out, subject_label_schema="subject_v1_lr")
    else:
        _write_source_subject_zarr(source, dataset_id="ds_b", session_uuid="ds_b",
                                   include_body=True, include_swim_bladder=True)
        _write_refined_subject_source(source)
        _export(source, out, source_stage_group="refined_subject_masks_runs",
                subject_run="refined_subject_masks_001",
                subject_label_schema="subject_v1_lr" if case == "refined_lr_to_lr"
                else "subject_v1_union")
    return out


@pytest.mark.parametrize("case", sorted(PRESERVED))
def test_a_source_without_seed_validity_exports_exactly_as_before(tmp_path, case):
    out = _preserved_case(tmp_path, case)
    assert export_digest(out) == PRESERVED[case]
