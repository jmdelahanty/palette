"""One owner for the published physical layout of subject-mask core arrays.

Producers (inference, finalization) and the publisher must agree on every
physical field of a publishable array.  These tests fail when a producer's
layout for a publishable array differs from the publisher's plan, and they
prove that publication copies same-layout stored shards without changing any
decoded value or digest.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

import fisheye.segmentation.infer_unet_subject_masks as inference
import fisheye.shared.zarr.subject_mask_core_publication as core_publication
from fisheye.shared.inference_timing import InferenceTimingProfiler
from fisheye.shared.subject_mask_chunks import (
    DEFAULT_MASK_PROBS_SHARD_ROIS,
    MASK_PROBS_LAYOUT_EXPLICIT,
    MASK_PROBS_LAYOUT_PUBLISHED,
)
from fisheye.shared.zarr.array_factory import create_array_from_plan
from fisheye.shared.zarr.storage_profiles import PUBLISHED_HTTP_V1
from fisheye.shared.zarr.subject_mask_schema import SubjectMaskDimensions
from fisheye.shared.zarr.subject_mask_storage import (
    SUBJECT_MASK_PUBLISHABLE_KINDS,
    SUBJECT_MASK_PUBLISHED_LAYOUT_POLICY,
    create_published_layout_subject_mask_array,
    published_subject_mask_array_layout,
    publishable_subject_mask_array_paths,
    subject_mask_array_has_published_layout,
)

_DIMENSIONS = (
    # (n_rois, n_channels, roi_height, roi_width)
    (1, 1, 64, 64),
    (7, 3, 64, 64),
    (1824, 3, 384, 384),
    (1825, 4, 384, 384),
    (181254, 3, 384, 384),
    (181254, 4, 384, 384),
)


def test_layout_policy_names_agree() -> None:
    assert MASK_PROBS_LAYOUT_PUBLISHED == SUBJECT_MASK_PUBLISHED_LAYOUT_POLICY
    assert MASK_PROBS_LAYOUT_EXPLICIT != MASK_PROBS_LAYOUT_PUBLISHED


@pytest.mark.parametrize("kind", SUBJECT_MASK_PUBLISHABLE_KINDS)
@pytest.mark.parametrize("dims", _DIMENSIONS)
@pytest.mark.parametrize("n_frames", [1, 17, 90000])
def test_producer_layout_equals_publisher_plan(
    kind: str, dims: tuple[int, int, int, int], n_frames: int
) -> None:
    n_rois, n_channels, height, width = dims
    _family, _schema, plans = core_publication._resolve_kind(
        kind,
        SubjectMaskDimensions(
            n_frames=n_frames,
            n_rois=n_rois,
            n_channels=n_channels,
            roi_height=height,
            roi_width=width,
        ),
        include_threshold_cache=False,
        profile=PUBLISHED_HTTP_V1,
    )
    publisher = {entry.rule.path: entry.plan for entry in plans.entries}
    producer_paths = publishable_subject_mask_array_paths(kind)
    assert set(producer_paths) - {"masks_roi"} <= set(publisher)
    assert set(publisher) - {"frame_row_offsets"} <= set(producer_paths)
    for path in producer_paths:
        if path not in publisher:
            continue  # raw threshold cache: only with include_threshold_cache
        _contract, plan = published_subject_mask_array_layout(
            kind,
            path,
            n_rois=n_rois,
            n_channels=n_channels,
            roi_height=height,
            roi_width=width,
        )
        assert plan == publisher[path], path


def test_frame_row_offsets_is_not_a_producer_array() -> None:
    with pytest.raises(ValueError, match="derived at publication"):
        published_subject_mask_array_layout(
            "refined_dense_core",
            "frame_row_offsets",
            n_rois=3,
            n_channels=1,
            roi_height=8,
            roi_width=8,
        )
    with pytest.raises(ValueError, match="not a publishable"):
        published_subject_mask_array_layout(
            "refined_dense_core",
            "mask_probs_roi",
            n_rois=3,
            n_channels=1,
            roi_height=8,
            roi_width=8,
        )


@pytest.mark.parametrize("kind", SUBJECT_MASK_PUBLISHABLE_KINDS)
def test_created_producer_arrays_declare_the_published_layout(
    tmp_path: Path, kind: str
) -> None:
    root = zarr.open_group(str(tmp_path / "draft.zarr"), mode="w", zarr_format=3)
    dims = dict(n_rois=37, n_channels=3, roi_height=16, roi_width=16)
    for path in publishable_subject_mask_array_paths(kind):
        parent, _, leaf = path.rpartition("/")
        group = root.require_group(parent) if parent else root
        array = create_published_layout_subject_mask_array(
            group, leaf, kind=kind, path=path, **dims
        )
        declaration = json.loads(
            (tmp_path / "draft.zarr" / path / "zarr.json").read_text()
        )
        assert subject_mask_array_has_published_layout(
            declaration, kind=kind, path=path, **dims
        ), path
        assert array.attrs["subject_mask_layout_policy"] == (
            SUBJECT_MASK_PUBLISHED_LAYOUT_POLICY
        )


def test_restated_layout_is_not_the_published_layout(tmp_path: Path) -> None:
    root = zarr.open_group(str(tmp_path / "old.zarr"), mode="w", zarr_format=3)
    # The historical raw draft: 2048-row shards of 32-row chunks.
    root.create_array(
        "mask_probs_roi",
        shape=(4096, 3, 16, 16),
        dtype=np.uint8,
        chunks=(32, 1, 16, 16),
        shards=(2048, 1, 16, 16),
        fill_value=0,
    )
    declaration = json.loads(
        (tmp_path / "old.zarr" / "mask_probs_roi" / "zarr.json").read_text()
    )
    assert not subject_mask_array_has_published_layout(
        declaration,
        kind="raw_probability_uint8",
        path="mask_probs_roi",
        n_rois=4096,
        n_channels=3,
        roi_height=16,
        roi_width=16,
    )


def _inference_args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = dict(
        mask_probs_layout=MASK_PROBS_LAYOUT_PUBLISHED,
        mask_probs_chunk_rois=32,
        mask_probs_shard_rois=DEFAULT_MASK_PROBS_SHARD_ROIS,
        mask_probs_dtype="uint8",
        write_masks_roi=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_inference_resolves_rows_from_the_layout_owner() -> None:
    args = _inference_args()
    inference._apply_published_probability_layout(
        args, total_rois=181254, n_channels=3, roi_height=384, roi_width=384
    )
    _contract, plan = published_subject_mask_array_layout(
        "raw_probability_uint8",
        "mask_probs_roi",
        n_rois=181254,
        n_channels=3,
        roi_height=384,
        roi_width=384,
    )
    assert plan.chunk_shape is not None and plan.shard_shape is not None
    assert args.mask_probs_chunk_rois == plan.chunk_shape[0]
    assert args.mask_probs_shard_rois == plan.shard_shape[0]


@pytest.mark.parametrize(
    "override",
    [
        {"mask_probs_chunk_rois": 16},
        {"mask_probs_shard_rois": 4096},
        {"mask_probs_shard_rois": None},
        {"write_masks_roi": True},
        {"mask_probs_dtype": "float16"},
    ],
)
def test_inference_refuses_restated_layout_numbers(override: dict) -> None:
    with pytest.raises(ValueError):
        inference._apply_published_probability_layout(
            _inference_args(**override),
            total_rois=100,
            n_channels=3,
            roi_height=16,
            roi_width=16,
        )


def _write_through_worker_path(group: zarr.Group, values: np.ndarray) -> zarr.Array:
    """Create and fill mask_probs_roi exactly as the inference writer does."""

    n_rois, n_channels, height, width = values.shape
    destination = create_published_layout_subject_mask_array(
        group,
        "mask_probs_roi",
        kind="raw_probability_uint8",
        path="mask_probs_roi",
        n_rois=n_rois,
        n_channels=n_channels,
        roi_height=height,
        roi_width=width,
    )
    shard_rows = int((destination.shards or destination.chunks)[0])
    writer = inference._DoubleBufferedProbabilityShardWriter(
        destination,
        shard_rows=shard_rows,
        profiler=InferenceTimingProfiler(enabled=False),
        buffer_count=2,
    )
    batch = 5
    for start in range(0, n_rois, batch):
        stop = min(n_rois, start + batch)
        writer[start:stop] = values[start:stop]
    writer.finish(validation_row_step=int(destination.chunks[0]))
    return destination


def test_worker_shard_writer_produces_published_layout(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    values = rng.integers(0, 255, size=(23, 3, 8, 8), dtype=np.uint8)
    values[3:9] = 0
    group = zarr.open_group(str(tmp_path / "raw.zarr"), mode="w", zarr_format=3)
    array = _write_through_worker_path(group, values)
    np.testing.assert_array_equal(np.asarray(array[...]), values)
    declaration = json.loads(
        (tmp_path / "raw.zarr" / "mask_probs_roi" / "zarr.json").read_text()
    )
    assert subject_mask_array_has_published_layout(
        declaration,
        kind="raw_probability_uint8",
        path="mask_probs_roi",
        n_rois=23,
        n_channels=3,
        roi_height=8,
        roi_width=8,
    )


def test_relayout_of_row_identity_arrays_preserves_values(tmp_path: Path) -> None:
    group = zarr.open_group(str(tmp_path / "raw.zarr"), mode="w", zarr_format=3)
    ids = np.arange(40, dtype=np.int64) * 3
    keys = np.arange(40, dtype=np.uint64) + 7
    frames = np.arange(40, dtype=np.int64) // 2
    xywh = np.arange(160, dtype=np.float32).reshape(40, 4)
    group.create_array("source_crop_row_ids", data=ids, chunks=(4096,))
    group.create_array("instance_key", data=keys, chunks=(16,))
    group.create_array("source_acquisition_frame_index", data=frames, chunks=(8,))
    group.create_array("source_crop_xywh", data=xywh, chunks=(4, 4))
    inference._relayout_published_raw_row_identity_arrays(
        group,
        kind="raw_probability_uint8",
        total_rois=40,
        n_channels=3,
        roi_height=8,
        roi_width=8,
    )
    for path, expected in (
        ("source_crop_row_ids", ids),
        ("instance_key", keys),
        ("source_acquisition_frame_index", frames),
        ("source_crop_xywh", xywh),
    ):
        np.testing.assert_array_equal(np.asarray(group[path][...]), expected)
        declaration = json.loads(
            (tmp_path / "raw.zarr" / path / "zarr.json").read_text()
        )
        assert subject_mask_array_has_published_layout(
            declaration,
            kind="raw_probability_uint8",
            path=path,
            n_rois=40,
            n_channels=3,
            roi_height=8,
            roi_width=8,
        ), path


# --- F2: publication copies same-layout stored shards -----------------------


def _small_shard_plan(dims: dict) -> tuple:
    """The real payload contract with a small multi-shard grid.

    Multi-shard planner output needs hundreds of megabytes; the copy mechanics
    are grid-generic, so the F2 tests use the same contract with a small grid.
    """

    contract, plan = published_subject_mask_array_layout(
        "raw_probability_uint8", "mask_probs_roi", **dims
    )
    plan = replace(
        plan,
        chunk_shape=(8, 1, dims["roi_height"], dims["roi_width"]),
        shard_shape=(64, 1, dims["roi_height"], dims["roi_width"]),
    )
    return contract, plan


def _small_shard_source(group: zarr.Group, values: np.ndarray) -> zarr.Array:
    """A same-layout draft written through the inference shard writer."""

    n_rois, n_channels, height, width = values.shape
    contract, plan = _small_shard_plan(
        dict(n_rois=n_rois, n_channels=n_channels, roi_height=height, roi_width=width)
    )
    destination = create_array_from_plan(
        group, name="mask_probs_roi", contract=contract, plan=plan, fill_value=0
    )
    writer = inference._DoubleBufferedProbabilityShardWriter(
        destination,
        shard_rows=int(plan.shard_shape[0]),
        profiler=InferenceTimingProfiler(enabled=False),
        buffer_count=2,
    )
    for start in range(0, n_rois, 5):
        writer[start : min(n_rois, start + 5)] = values[start : start + 5]
    writer.finish(validation_row_step=int(plan.chunk_shape[0]))
    return destination


def _publisher_destination(
    root: zarr.Group, path: str, dims: dict, *, small_shards: bool = False
) -> tuple:
    if small_shards:
        contract, plan = _small_shard_plan(dims)
    else:
        contract, plan = published_subject_mask_array_layout(
            "raw_probability_uint8", path, **dims
        )
    parent, _, leaf = path.rpartition("/")
    group = root.require_group(parent) if parent else root
    array = create_array_from_plan(
        group,
        name=leaf,
        contract=contract,
        plan=plan,
        fill_value=0,
        attributes={"benchmark_only": True},
    )
    return array, contract, plan


def _stored_files(array_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(array_dir)): path.read_bytes()
        for path in sorted(array_dir.rglob("*"))
        if path.is_file() and path.name != "zarr.json"
    }


def _unit_record(values: np.ndarray, rows: int) -> dict:
    return {
        "digest_algorithm": core_publication.SUBJECT_MASK_ARRAY_UNIT_DIGEST_ALGORITHM,
        "units": [
            {
                "start_row": start,
                "stop_row": min(len(values), start + rows),
                "sha256": hashlib.sha256(
                    np.ascontiguousarray(values[start : start + rows]).view(np.uint8)
                ).hexdigest(),
            }
            for start in range(0, len(values), rows)
        ],
    }


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("record_kind", ["none", "whole", "units"])
def test_same_layout_publication_copies_shards_with_identical_bytes_and_digests(
    tmp_path: Path, workers: int, record_kind: str
) -> None:
    rng = np.random.default_rng(7)
    n_rois = 300  # several shards plus a partial last shard
    values = rng.integers(0, 255, size=(n_rois, 2, 4, 4), dtype=np.uint8)
    values[64:128] = 0  # one whole all-fill shard row band
    values[140:150] = 0  # all-fill inner chunks inside a stored shard
    dims = dict(n_rois=n_rois, n_channels=2, roi_height=4, roi_width=4)
    draft = zarr.open_group(str(tmp_path / "draft.zarr"), mode="w", zarr_format=3)
    source = _small_shard_source(draft, values)
    record = {
        "none": None,
        "whole": {
            "digest_algorithm": core_publication.SUBJECT_MASK_ARRAY_DIGEST_ALGORITHM,
            "sha256": hashlib.sha256(values.view(np.uint8)).hexdigest(),
        },
        "units": _unit_record(values, 48),  # receipt units off the shard grid
    }[record_kind]

    reencoded_root = zarr.open_group(
        str(tmp_path / "reencode.zarr"), mode="w", zarr_format=3
    )
    destination, contract, plan = _publisher_destination(
        reencoded_root, "mask_probs_roi", dims, small_shards=True
    )
    reencoded = core_publication._write_physical_units(
        destination,
        values,  # an in-memory source always takes the re-encode path
        plan,
        source_validation_record=record,
        physical_unit_workers=workers,
        contract=contract,
    )
    copied_root = zarr.open_group(str(tmp_path / "copy.zarr"), mode="w", zarr_format=3)
    destination, contract, plan = _publisher_destination(
        copied_root, "mask_probs_roi", dims, small_shards=True
    )
    copied = core_publication._write_physical_units(
        destination,
        source,
        plan,
        source_validation_record=record,
        physical_unit_workers=workers,
        contract=contract,
    )

    bands = len(range(0, n_rois, plan.shard_shape[0]))
    assert reencoded["same_layout_stored_unit_copy_count"] == 0
    assert copied["same_layout_stored_unit_copy_count"] == bands
    assert copied["boundary_reencode_count"] == 0
    for key in ("sha256", "digest_algorithm", "bounded_reopen_samples", "shape"):
        assert copied[key] == reencoded[key], key
    assert copied["physical_write_count"] == reencoded["physical_write_count"]
    assert _stored_files(tmp_path / "copy.zarr" / "mask_probs_roi") == _stored_files(
        tmp_path / "reencode.zarr" / "mask_probs_roi"
    )
    np.testing.assert_array_equal(np.asarray(destination[...]), values)


def test_same_layout_copy_refuses_bytes_that_differ_from_the_receipt(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(8)
    values = rng.integers(0, 255, size=(300, 1, 4, 4), dtype=np.uint8)
    dims = dict(n_rois=300, n_channels=1, roi_height=4, roi_width=4)
    draft = zarr.open_group(str(tmp_path / "draft.zarr"), mode="w", zarr_format=3)
    source = _small_shard_source(draft, values)
    record = _unit_record(values, 48)
    tampered = values[200:201].copy()
    tampered[...] ^= 1
    source[200:201] = tampered  # stored bytes no longer match the receipt
    root = zarr.open_group(str(tmp_path / "copy.zarr"), mode="w", zarr_format=3)
    destination, contract, plan = _publisher_destination(
        root, "mask_probs_roi", dims, small_shards=True
    )
    with pytest.raises(RuntimeError, match="validated source receipt"):
        core_publication._write_physical_units(
            destination,
            source,
            plan,
            source_validation_record=record,
            contract=contract,
        )


def test_other_layouts_and_unbound_contracts_take_the_reencode_path(
    tmp_path: Path,
) -> None:
    values = (np.arange(300 * 2 * 4 * 4, dtype=np.uint64) % 251).astype(np.uint8)
    values = values.reshape(300, 2, 4, 4)
    dims = dict(n_rois=300, n_channels=2, roi_height=4, roi_width=4)
    old = zarr.open_group(str(tmp_path / "old.zarr"), mode="w", zarr_format=3)
    old_source = old.create_array(
        "mask_probs_roi",
        data=values,
        chunks=(32, 1, 4, 4),
        shards=(128, 1, 4, 4),
    )
    root = zarr.open_group(str(tmp_path / "a.zarr"), mode="w", zarr_format=3)
    destination, contract, plan = _publisher_destination(
        root, "mask_probs_roi", dims, small_shards=True
    )
    receipt = core_publication._write_physical_units(
        destination, old_source, plan, contract=contract
    )
    assert receipt["same_layout_stored_unit_copy_count"] == 0
    np.testing.assert_array_equal(np.asarray(destination[...]), values)

    draft = zarr.open_group(str(tmp_path / "draft.zarr"), mode="w", zarr_format=3)
    source = _small_shard_source(draft, values)
    root = zarr.open_group(str(tmp_path / "b.zarr"), mode="w", zarr_format=3)
    destination, _contract, plan = _publisher_destination(
        root, "mask_probs_roi", dims, small_shards=True
    )
    receipt = core_publication._write_physical_units(destination, source, plan)
    assert receipt["same_layout_stored_unit_copy_count"] == 0


def test_same_layout_copy_of_unsharded_and_small_arrays(tmp_path: Path) -> None:
    dims = dict(n_rois=300, n_channels=3, roi_height=4, roi_width=4)
    rng = np.random.default_rng(9)
    cases = {
        "metrics/mask_present": rng.integers(0, 2, size=(300, 3)).astype(bool),
        "metrics/bbox_xyxy": rng.random((300, 3, 4), dtype=np.float32),
        "source_crop_row_ids": np.arange(300, dtype=np.int64),
    }
    draft = zarr.open_group(str(tmp_path / "draft.zarr"), mode="w", zarr_format=3)
    for path, values in cases.items():
        parent, _, leaf = path.rpartition("/")
        group = draft.require_group(parent) if parent else draft
        create_published_layout_subject_mask_array(
            group, leaf, kind="raw_probability_uint8", path=path, **dims
        )[...] = values
    for path, values in cases.items():
        outputs: dict[str, object] = {}
        for name, source in (("copy", draft[path]), ("encode", values)):
            store = tmp_path / f"{name}_{path.replace('/', '_')}.zarr"
            root = zarr.open_group(str(store), mode="w", zarr_format=3)
            destination, contract, plan = _publisher_destination(root, path, dims)
            outputs[name] = core_publication._write_physical_units(
                destination, source, plan, contract=contract
            )
            np.testing.assert_array_equal(np.asarray(destination[...]), values)
            outputs[name + "_files"] = _stored_files(store / path)
        copy_receipt = outputs["copy"]
        encode_receipt = outputs["encode"]
        assert isinstance(copy_receipt, dict) and isinstance(encode_receipt, dict)
        assert copy_receipt["same_layout_stored_unit_copy_count"] >= 1
        assert copy_receipt["sha256"] == encode_receipt["sha256"]
        assert outputs["copy_files"] == outputs["encode_files"], path
