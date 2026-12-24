"""What the subject-mask training export writes for runs without the 2026-12-23 options.

Design: docs/design/2026-12-23-sam3-retrain-export/README.md ("What must not
change"). The export gained explicit options (a per-source selection receipt,
a split by recording). An export that uses none of them must stay as it was:
every file path, every array's metadata and values, and every attribute,
except what differs from run to run by construction (timestamps, the run
provenance with its git identity, and the temporary folder in source paths).

The digests were captured on the export code at 67843732a, before the options
existed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.utils.export_subject_mask_training_zarr import (
    SubjectMergeSourceSpec,
    export_merged_subject_mask_training_zarr_from_sources,
)
from tests.unit.fisheye.test_export_subject_mask_seed_validity import (
    _approve_all,
    _editable,
    _export,
    _seeded_store,
)
from tests.unit.fisheye.test_export_subject_mask_training_zarr import (
    _write_refined_subject_source,
    _write_source_subject_zarr,
)

# Attribute keys whose values differ between two runs of the same export.
_VOLATILE_KEYS = frozenset({
    "created_at_utc", "palette_run_started_at_utc", "palette_run_completed_at_utc", "run_provenance",
})


def _normalize(value: Any, tmp: str) -> Any:
    if isinstance(value, dict):
        return {key: _normalize(item, tmp) for key, item in value.items() if key not in _VOLATILE_KEYS}
    if isinstance(value, list):
        return [_normalize(item, tmp) for item in value]
    if isinstance(value, str):
        return value.replace(tmp, "<TMP>")
    return value


def export_tree_digest(out: Path, tmp: Path) -> str:
    """Digest of an export: file paths, array metadata and values, attributes (normalized)."""

    tmp_text = str(Path(tmp).resolve())
    digest = hashlib.sha256()
    files = sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())
    digest.update(json.dumps([name for name in files if "/c/" not in name and not name.startswith("c/")]).encode())
    for name in files:
        if not name.endswith("zarr.json"):
            continue
        document = json.loads((out / name).read_text())
        document["attributes"] = _normalize(document.get("attributes", {}), tmp_text)
        digest.update(name.encode() + b"\0" + json.dumps(document, sort_keys=True).encode() + b"\0")
        if document.get("node_type") == "array":
            array = zarr.open_array(str(out / Path(name).parent), mode="r")
            values = np.asarray(array[...])
            if values.dtype == object or values.dtype.kind in "UT":
                data = json.dumps([_normalize(str(item), tmp_text) for item in values.reshape(-1)]).encode()
            else:
                data = np.ascontiguousarray(values).tobytes()
            digest.update(data + b"\0")
    return digest.hexdigest()


def _case(tmp_path: Path, case: str) -> Path:
    out = tmp_path / "out.zarr"
    if case in {"raw_lr_to_lr", "refined_lr_to_lr", "refined_lr_to_union"}:
        source = tmp_path / "source.zarr"
        if case == "raw_lr_to_lr":
            _write_source_subject_zarr(source, dataset_id="ds_a", session_uuid="ds_a")
            _export(source, out, subject_label_schema="subject_v1_lr")
        else:
            _write_source_subject_zarr(source, dataset_id="ds_b", session_uuid="ds_b",
                                       include_body=True, include_swim_bladder=True)
            _write_refined_subject_source(source)
            _export(source, out, source_stage_group="refined_subject_masks_runs",
                    subject_run="refined_subject_masks_001",
                    subject_label_schema="subject_v1_lr" if case == "refined_lr_to_lr" else "subject_v1_union")
    elif case == "seeded_editable_lr":
        store = _seeded_store(tmp_path)
        _editable(store)
        _approve_all(store)
        _export(store, out, source_stage_group="refined_subject_masks_runs", subject_run="refined_seed_001",
                subject_label_schema="subject_v1_lr")
    elif case == "two_sources_three_splits":
        first = tmp_path / "a.zarr"
        second = tmp_path / "b.zarr"
        _write_source_subject_zarr(first, dataset_id="ds_a", session_uuid="ds_a",
                                   include_body=True, include_swim_bladder=True)
        _write_source_subject_zarr(second, dataset_id="ds_c", session_uuid="ds_c", frame_start=300,
                                   include_body=True, include_swim_bladder=True)
        export_merged_subject_mask_training_zarr_from_sources(
            source_specs=[SubjectMergeSourceSpec(first), SubjectMergeSourceSpec(second)],
            out_zarr=out, subject_label_schema="auto", train_ratio=0.5, val_ratio=0.25,
            test_ratio=0.25, split_seed=7, run_name="export_run",
        )
    else:  # pragma: no cover
        raise AssertionError(case)
    return out


GOLDEN = {
    "raw_lr_to_lr": "4fd120ab001cd5a3a8ea0bb9328dd17a056f2cfd39f09d041307a49d399126f3",
    "refined_lr_to_lr": "700bc65dfa3ec65d72e7e0a1cf1047edaed2a6cf1e4e4dd98c6e9a29c02e8a60",
    "refined_lr_to_union": "2b354998c78e64247572862aaee00feb9bdac6e23da71abfb5a08a37c256917a",
    "seeded_editable_lr": "341dfdd097dcc3b7282a0c44504184bbd2bd29f4339df40bcf64b420eb48d487",
    "two_sources_three_splits": "93837c219ff5ab6d684cd9034324f54655eb669bfb0cfbbded68f04c02771937",
}


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_an_export_without_the_new_options_is_unchanged(tmp_path, case):
    out = _case(tmp_path, case)
    assert export_tree_digest(out, tmp_path) == GOLDEN[case]


def test_the_validator_refuses_a_corrupt_mask_chunk_of_an_export_without_the_new_options(tmp_path):
    """Review of PR #653: the validator must still decode every mask chunk, as on main."""

    from fisheye.utils.export_subject_mask_training_zarr import validate_merged_subject_mask_training_zarr

    out = _case(tmp_path, "refined_lr_to_lr")
    assert validate_merged_subject_mask_training_zarr(out)["total_samples"] > 0
    chunk = next(path for path in sorted((out / "subject_mask_runs").rglob("*"))
                 if path.is_file() and "masks_roi/c" in path.as_posix())
    chunk.write_bytes(b"\0garbage")
    with pytest.raises(ValueError, match="cannot be read"):
        validate_merged_subject_mask_training_zarr(out)
