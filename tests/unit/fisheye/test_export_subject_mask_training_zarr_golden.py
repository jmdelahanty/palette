"""What the subject-mask training export writes for runs without the 2026-12-23 options.

Design: docs/design/2026-12-23-sam3-retrain-export/README.md ("What must not
change"). The export gained explicit options (a per-source selection receipt,
a split by recording). An export that uses none of them must stay as it was:
every file path, every array's shape, data type, chunk shape, fill value and
values, and every attribute, except what differs from run to run by
construction (timestamps, the run provenance with its git identity, and the
temporary folder in source paths).

The digest reads arrays and attributes through zarr and never hashes a
``zarr.json`` document: how zarr serializes array metadata (codec
configuration, consolidated metadata at the root) differs between zarr
releases (3.1.3 here, 3.1.6 in CI), and is physical layout, not what the
export promises.

The digests were captured on the export code at 67843732a, before the options
existed, with this digest function.

Since 2026-12-24 every merged export also records what it read from each
source (``training_export["source_run_digests"]``,
``fisheye.shared.training_export_source_digest``). The digest function takes
that one key out of the root attribute ``training_export``, after checking it
is a well-formed record, and hashes everything else as before. The digests
below are still the ones captured at 67843732a: apart from that key (and the
run provenance, whose ``params`` hold a copy of ``training_export``), such an
export is what it was.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.shared.training_export_source_digest import (
    SOURCE_RUN_DIGESTS_KEY,
    validate_source_run_digests,
)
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


def _array_record(array: zarr.Array, tmp_text: str) -> tuple[dict[str, Any], bytes]:
    values = np.asarray(array[...])
    if values.dtype == object or values.dtype.kind in "UT":
        data_type = "string"
        fill_value: Any = _normalize(str(array.fill_value), tmp_text)
        data = json.dumps([_normalize(str(item), tmp_text) for item in values.reshape(-1)]).encode()
    else:
        data_type = values.dtype.str
        fill_value = np.asarray(array.fill_value).tolist()
        data = np.ascontiguousarray(values).tobytes()
    record = {
        "shape": [int(size) for size in array.shape],
        "data_type": data_type,
        "chunk_shape": [int(size) for size in array.chunks],
        "fill_value": fill_value,
        "attributes": _normalize(dict(array.attrs), tmp_text),
    }
    return record, data


def _without_source_run_digests(root_attributes: dict[str, Any]) -> dict[str, Any]:
    """The root attributes without ``training_export["source_run_digests"]``, which must be there and valid."""

    training_export = dict(root_attributes["training_export"])
    validate_source_run_digests(training_export.pop(SOURCE_RUN_DIGESTS_KEY))
    return {**root_attributes, "training_export": training_export}


def export_tree_digest(out: Path, tmp: Path) -> str:
    """Digest of an export: file paths, then every group's attributes and every array's record and values."""

    tmp_text = str(Path(tmp).resolve())
    digest = hashlib.sha256()
    files = sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())
    digest.update(json.dumps([name for name in files if "/c/" not in name and not name.startswith("c/")]).encode())
    for name in files:
        if not name.endswith("zarr.json"):
            continue
        node_path = out / Path(name).parent
        node_type = json.loads((out / name).read_text()).get("node_type")
        if node_type == "array":
            record, data = _array_record(zarr.open_array(str(node_path), mode="r"), tmp_text)
        else:
            group = zarr.open_group(str(node_path), mode="r", use_consolidated=False)
            attributes = dict(group.attrs)
            if name == "zarr.json":
                attributes = _without_source_run_digests(attributes)
            record, data = {"attributes": _normalize(attributes, tmp_text)}, b""
        record["node_type"] = node_type
        digest.update(name.encode() + b"\0" + json.dumps(record, sort_keys=True).encode() + b"\0" + data + b"\0")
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
    "raw_lr_to_lr": "e96927700c0e055aa8172346133a1384e122c4792a01dd83963ee8655fd99f7d",
    "refined_lr_to_lr": "4a43ba8de19ec5c1736db743a81c2d2ee1082e01278e0602f777c499ca7e61a3",
    "refined_lr_to_union": "47dc4140fff4f84d66e74fb737c63bcd427a5dc27508b2dde63a3d57417d60e8",
    "seeded_editable_lr": "3cdef2d9a79b103e9f91ad0acd4267fdccc18edb7eeda9e821b6d9b476b4fd86",
    "two_sources_three_splits": "16df25b1ff308e6cbc85eba8a2a9fa9ca2065300613276d825d0ce9d42c5ae7c",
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
