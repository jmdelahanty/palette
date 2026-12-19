"""The refined (finalizer) draft is written in the published core layout.

These tests fail when the finalizer's layout for a publishable refined array
differs from the layout owner's definition
(:mod:`fisheye.shared.zarr.subject_mask_storage`), when its workers could
write into the same ``masks_roi`` shard, or when the stored shards differ from
what the publisher's own encode would produce.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.refinement import finalize_subject_masks as mod
import fisheye.shared.zarr.subject_mask_core_publication as core_publication
import fisheye.shared.zarr.subject_mask_storage as storage
from fisheye.shared.subject_mask_chunks import (
    MASK_PROBS_LAYOUT_PUBLISHED,
    REFINED_MASKS_LAYOUT_EXPLICIT,
    REFINED_MASKS_LAYOUT_PUBLISHED,
)
from fisheye.shared.zarr.array_factory import create_array_from_plan
from fisheye.shared.zarr_row_chunk_updates import update_rows_by_chunk
from fisheye.shared.zarr.subject_mask_storage import (
    SUBJECT_MASK_PUBLISHED_LAYOUT_POLICY,
    published_subject_mask_array_layout,
    publishable_subject_mask_array_paths,
    subject_mask_array_has_published_layout,
)
from fisheye.tune import refined_subject_mask_review as review_mod

_KIND = "refined_dense_core"
_ROI = 10
_SMALL_SHARD_ROWS = 16
_SMALL_INNER_ROWS = 8
_REAL_ROI = 384


def _patch_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        review_mod,
        "get_git_info",
        lambda repo_path=None: {  # noqa: ARG005
            "commit_hash": "c" * 40,
            "short_hash": "cccccccc",
            "branch": "main",
            "is_dirty": False,
            "remote_url": "git@example.com:palette.git",
        },
    )
    monkeypatch.setattr(
        review_mod,
        "get_environment_info",
        lambda **kwargs: {  # noqa: ARG005
            "environment": {"python": "3.12"},
            "platform": {
                "hostname": "finalize-host",
                "system": "Linux",
                "release": "6.8",
                "python_version": "3.12.0",
                "machine": "x86_64",
            },
        },
    )


def _small_shard_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The owner's real contracts with a small multi-shard masks_roi grid.

    The production grid (1824-row shards of 384x384 planes) needs hundreds of
    megabytes per shard; the band mechanics are grid-generic.  Both the owner
    and the finalizer resolve the layout through the same patched function,
    exactly as they share the real one.
    """

    real = storage.published_subject_mask_array_layout

    def small(kind, path, **dims):
        contract, plan = real(kind, path, **dims)
        if str(path).strip("/") == "masks_roi" and plan.shard_shape is not None:
            plan = replace(
                plan,
                chunk_shape=(_SMALL_INNER_ROWS, *plan.chunk_shape[1:]),
                shard_shape=(_SMALL_SHARD_ROWS, *plan.shard_shape[1:]),
            )
        elif str(path).strip("/") == "masks_roi":
            plan = replace(
                plan,
                chunk_shape=(_SMALL_INNER_ROWS, *plan.chunk_shape[1:]),
                shard_shape=(_SMALL_SHARD_ROWS, *plan.chunk_shape[1:]),
            )
        return contract, plan

    monkeypatch.setattr(storage, "published_subject_mask_array_layout", small)
    monkeypatch.setattr(mod, "published_subject_mask_array_layout", small)


def _build_root(store_path: Path, n_rows: int, *, seed: int = 3) -> zarr.Group:
    """A legacy-lineage raw probability run with ``n_rows`` varied rows."""

    rng = np.random.default_rng(seed)
    root = zarr.open_group(str(store_path), mode="w")
    crop_parent = root.create_group("crop_runs")
    crop_parent.attrs["latest"] = "crop_001"
    crop = crop_parent.create_group("crop_001")
    crop.attrs["crop_storage_mode"] = "materialized"
    crop.attrs["crop_signature"] = {"signature_version": 2, "crop_revision": 7}
    crop.attrs["crop_revision"] = 7
    crop.attrs["detect_review_status_ref"] = (
        "refined_detect_runs/refined_detect_001/review_status"
    )
    frames = np.arange(10, 10 + n_rows, dtype=np.int32)
    crop.create_array(
        "roi_images", data=np.zeros((n_rows, _ROI, _ROI), dtype=np.uint8)
    )
    crop.create_array("frame_indices", data=frames)

    kp_parent = root.create_group("refined_keypoints_runs")
    kp_parent.attrs["latest"] = "refined_kp_001"
    kp = kp_parent.create_group("refined_kp_001")
    kp.attrs["keypoint_labels"] = ["swim_bladder", "eye_left", "eye_right"]
    keypoints = np.tile(
        np.asarray([[5.0, 6.0], [2.0, 3.0], [7.0, 3.0]], dtype=np.float32),
        (n_rows, 1, 1),
    )
    kp.create_array("keypoints_roi", data=keypoints)
    kp.create_array("detection_success", data=np.ones((n_rows,), dtype=bool))
    kp.create_array(
        "source_crop_row_ids", data=np.arange(n_rows, dtype=np.int64)
    )

    parent = root.create_group("subject_mask_runs")
    parent.attrs["latest"] = "subject_probs_001"
    run = parent.create_group("subject_probs_001")
    run.attrs.update(
        {
            "source_crop_run": "crop_001",
            "source_crop_storage_mode": "materialized",
            "source_crop_signature": {"signature_version": 2, "crop_revision": 7},
            "source_crop_revision": 7,
            "source_detect_review_status_ref": (
                "refined_detect_runs/refined_detect_001/review_status"
            ),
            "method": "unet_subject_masks_v1",
            "mask_labels": ["subject_body", "eyes_union", "swim_bladder"],
            "label_schema_id": "subject_v1_union_eyes",
            "source_keypoints_run": "refined_kp_001",
            "source_keypoint_run": "refined_kp_001",
            "source_keypoint_group": "refined_keypoints_runs",
            "created_at_utc": "2026-04-01T00:00:00+00:00",
            "probabilities_encoding": "linear_uint8_0_255",
            "mask_probability_threshold": 0.5,
        }
    )
    run.create_array("detection_source", data=np.zeros((n_rows,), dtype=np.int8))
    run.create_array("frame_indices", data=frames)
    run.create_array("detection_indices", data=np.arange(n_rows, dtype=np.int32))
    run.create_array("frame_counts", data=np.ones((n_rows,), dtype=np.int32))
    run.create_array("available_channels", data=np.ones((3,), dtype=bool))
    run.create_array("source_crop_row_ids", data=np.arange(n_rows, dtype=np.int64))
    run.create_array(
        "instance_key", data=np.arange(1000, 1000 + n_rows, dtype=np.uint64)
    )
    probs = np.zeros((n_rows, 3, _ROI, _ROI), dtype=np.uint8)
    for row in range(n_rows):
        top, left = rng.integers(1, 3, size=2)
        size = int(rng.integers(4, 8))
        probs[row, 0, top : top + size, left : left + size] = 255
        if row % 5:
            probs[row, 1, 1:4, 1:4] = 255
            probs[row, 1, 1:4, 6:9] = 255
        if row % 3:
            probs[row, 2, 5:8, 4:7] = 255
    run.create_array("mask_probs_roi", data=probs)
    return root


def _finalize(
    root: zarr.Group,
    zarr_path: Path,
    refined_run: str,
    *,
    layout: str,
    backend: str = "process_shards",
    num_workers: int = 3,
    chunk_size: int = 5,
) -> dict:
    return mod.finalize_subject_mask_run(
        root,
        zarr_path=zarr_path,
        subject_run="subject_probs_001",
        refined_run=refined_run,
        components=("subject_body", "eye_left", "eye_right", "swim_bladder"),
        chunk_size=chunk_size,
        write_component_contours=False,
        write_sampled_component_contours=False,
        execution_backend=backend,
        num_workers=num_workers,
        dense_mask_layout=layout,
    )


def _array_paths(run_dir: Path) -> list[str]:
    return sorted(
        str(path.parent.relative_to(run_dir))
        for path in run_dir.rglob("zarr.json")
        if json.loads(path.read_text()).get("node_type") == "array"
    )


def _stored_files(array_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(array_dir)): path.read_bytes()
        for path in sorted(array_dir.rglob("*"))
        if path.is_file() and path.name != "zarr.json"
    }


def test_refined_policy_names_agree() -> None:
    assert REFINED_MASKS_LAYOUT_PUBLISHED == SUBJECT_MASK_PUBLISHED_LAYOUT_POLICY
    assert REFINED_MASKS_LAYOUT_PUBLISHED == MASK_PROBS_LAYOUT_PUBLISHED
    assert REFINED_MASKS_LAYOUT_EXPLICIT != REFINED_MASKS_LAYOUT_PUBLISHED


@pytest.mark.parametrize("n_rows", [1, 1824, 1825, 181254])
def test_finalizer_band_rows_are_the_owner_masks_roi_shard(n_rows: int) -> None:
    _contract, plan = published_subject_mask_array_layout(
        _KIND,
        "masks_roi",
        n_rois=n_rows,
        n_channels=4,
        roi_height=_REAL_ROI,
        roi_width=_REAL_ROI,
    )
    unit = plan.shard_shape or plan.chunk_shape
    assert mod._published_dense_mask_band_rows(
        total_rows=n_rows, component_count=4, height=_REAL_ROI, width=_REAL_ROI
    ) == int(unit[0])


def test_band_partition_gives_each_worker_whole_production_shards() -> None:
    total, band = 181254, 1824
    chunks = mod._band_aligned_row_chunks(total, band, 256)
    assert chunks[0] == (0, 256) and chunks[7] == (1792, 1824)
    assert chunks[8] == (1824, 2080)
    assert sum(stop - start for start, stop in chunks) == total
    assert all((stop - 1) // band == start // band for start, stop in chunks)
    shards = mod._band_aligned_chunk_shards(chunks, band_rows=band, num_workers=16)
    assert len(shards) == 16
    seen: set[int] = set()
    for shard in shards:
        first, last = int(shard[0][1]), int(shard[-1][2])
        assert first % band == 0
        assert last % band == 0 or last == total
        bands = {int(start) // band for _i, start, _s in shard}
        assert not (bands & seen)
        seen |= bands
    assert seen == set(range(-(-total // band)))
    summary = mod._published_worker_partition_summary(
        chunks,
        band_rows=band,
        requested_workers=16,
        execution_backend="process_shards",
    )
    assert summary["band_count"] == 100
    assert summary["effective_worker_count"] == 16
    assert sorted(summary["worker_band_counts"]) == [6] * 12 + [7] * 4
    with pytest.raises(ValueError, match="crosses"):
        mod._band_aligned_chunk_shards([(0, 256), (256, 2000)], band_rows=band, num_workers=2)


def test_published_layout_refuses_restated_rows_and_seed_rasters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_provenance(monkeypatch)
    zarr_path = tmp_path / "refuse.zarr"
    root = _build_root(zarr_path, 4)
    with pytest.raises(ValueError, match="do not pass dense_mask_row_chunk"):
        mod.finalize_subject_mask_run(
            root,
            zarr_path=zarr_path,
            subject_run="subject_probs_001",
            refined_run="refused",
            dense_mask_row_chunk=256,
            dense_mask_layout=REFINED_MASKS_LAYOUT_PUBLISHED,
        )
    with pytest.raises(ValueError, match="source_seed_masks_roi"):
        mod.finalize_subject_mask_run(
            root,
            zarr_path=zarr_path,
            subject_run="subject_probs_001",
            refined_run="refused",
            retain_source_seeds=True,
            dense_mask_layout=REFINED_MASKS_LAYOUT_PUBLISHED,
        )
    with pytest.raises(ValueError, match="dense_mask_layout must be one of"):
        mod.finalize_subject_mask_run(
            root,
            zarr_path=zarr_path,
            subject_run="subject_probs_001",
            refined_run="refused",
            dense_mask_layout="published_core_layout_v0",
        )


@pytest.mark.parametrize("backend,workers", [("process_shards", 3), ("serial_driver", None)])
def test_finalizer_writes_every_publishable_refined_array_in_the_owner_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
    workers: int | None,
) -> None:
    """Guard: a finalizer layout that differs from the owner's fails here."""

    _patch_provenance(monkeypatch)
    _small_shard_layout(monkeypatch)
    n_rows = 37  # two whole 16-row bands plus a partial one
    zarr_path = tmp_path / "published.zarr"
    root = _build_root(zarr_path, n_rows)
    summary = _finalize(
        root,
        zarr_path,
        "refined_published",
        layout=REFINED_MASKS_LAYOUT_PUBLISHED,
        backend=backend,
        num_workers=workers or 1,
    )
    run_dir = zarr_path / "refined_subject_masks_runs" / "refined_published"
    dims = dict(n_rois=n_rows, n_channels=4, roi_height=_ROI, roi_width=_ROI)
    checked = []
    for path in publishable_subject_mask_array_paths(_KIND):
        declaration_path = run_dir / path / "zarr.json"
        if not declaration_path.exists():
            # instance_key/source_acquisition_frame_index/source_crop_xywh of
            # the legacy-lineage path come from the crop at publication.
            assert path in {
                "instance_key",
                "source_acquisition_frame_index",
                "source_crop_xywh",
            }, path
            continue
        declaration = json.loads(declaration_path.read_text())
        assert subject_mask_array_has_published_layout(
            declaration, kind=_KIND, path=path, **dims
        ), path
        assert declaration["attributes"]["subject_mask_layout_policy"] == (
            SUBJECT_MASK_PUBLISHED_LAYOUT_POLICY
        )
        checked.append(path)
    assert {
        "masks_roi",
        "available_channels",
        "source_crop_row_ids",
        "instance_key",
        "metrics/mask_present",
        "metrics/area_px",
        "metrics/centroid_xy",
        "metrics/centroid_valid",
        "metrics/bbox_xyxy",
        "metrics/bbox_valid",
    } <= set(checked)
    assert json.loads((run_dir / "masks_roi" / "zarr.json").read_text())[
        "chunk_grid"
    ]["configuration"]["chunk_shape"][0] == _SMALL_SHARD_ROWS

    run = root["refined_subject_masks_runs/refined_published"]
    partition = run.attrs["dense_mask_worker_partition"]
    assert partition["band_rows"] == _SMALL_SHARD_ROWS
    assert partition["band_count"] == 3
    for start, stop in partition["worker_row_ranges"]:
        assert start % _SMALL_SHARD_ROWS == 0
        assert stop % _SMALL_SHARD_ROWS == 0 or stop == n_rows
    assert run.attrs["dense_mask_layout"] == REFINED_MASKS_LAYOUT_PUBLISHED
    assert run.attrs["chunk_alignment"] == "published_masks_roi_shard_band"
    assert run.attrs["provenance"]["parameters"]["dense_mask_worker_partition"] == (
        partition
    )
    assert summary["chunk_count"] == len(
        mod._band_aligned_row_chunks(n_rows, _SMALL_SHARD_ROWS, 5)
    )
    # Worker receipt units are whole shard bands.
    receipt = json.loads((run_dir / "worker_semantic_receipt.json").read_text())
    arrays = receipt["payload"]["arrays"]
    for path in ("masks_roi", "metrics/area_px", "metrics/bbox_xyxy"):
        assert [
            (unit["start_row"], unit["stop_row"]) for unit in arrays[path]["units"]
        ] == [(0, 16), (16, 32), (32, 37)], path


def test_published_and_explicit_finalization_decode_identically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_provenance(monkeypatch)
    _small_shard_layout(monkeypatch)
    n_rows = 37
    zarr_path = tmp_path / "both.zarr"
    root = _build_root(zarr_path, n_rows)
    _finalize(root, zarr_path, "explicit", layout=REFINED_MASKS_LAYOUT_EXPLICIT)
    _finalize(root, zarr_path, "published", layout=REFINED_MASKS_LAYOUT_PUBLISHED)
    explicit_dir = zarr_path / "refined_subject_masks_runs" / "explicit"
    published_dir = zarr_path / "refined_subject_masks_runs" / "published"
    explicit = root["refined_subject_masks_runs/explicit"]
    published = root["refined_subject_masks_runs/published"]
    assert _array_paths(explicit_dir) == _array_paths(published_dir)
    for path in _array_paths(explicit_dir):
        left = np.asarray(explicit[path][...])
        right = np.asarray(published[path][...])
        assert left.dtype == right.dtype, path
        # Bitwise: floats (and any NaN payloads) must match exactly.
        assert left.tobytes() == right.tobytes(), path
    assert np.count_nonzero(np.asarray(published["masks_roi"][...])) > 0
    # Same scientific identity; only the evidence row units differ.
    attr = mod.REFINED_SUBJECT_MASK_SCIENTIFIC_IDENTITY_ATTR
    assert explicit.attrs[attr]["digest"] == published.attrs[attr]["digest"]


def test_published_draft_shards_equal_the_publisher_encode_and_take_the_copy_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_provenance(monkeypatch)
    _small_shard_layout(monkeypatch)
    n_rows = 37
    zarr_path = tmp_path / "draft.zarr"
    root = _build_root(zarr_path, n_rows)
    _finalize(root, zarr_path, "published", layout=REFINED_MASKS_LAYOUT_PUBLISHED)
    draft = root["refined_subject_masks_runs/published"]
    run_dir = zarr_path / "refined_subject_masks_runs" / "published"
    dims = dict(n_rois=n_rows, n_channels=4, roi_height=_ROI, roi_width=_ROI)

    destination_root = zarr.open_group(str(tmp_path / "pub.zarr"), mode="w")
    for path in (
        "masks_roi",
        "available_channels",
        "source_crop_row_ids",
        "metrics/area_px",
        "metrics/bbox_valid",
    ):
        contract, plan = storage.published_subject_mask_array_layout(
            _KIND, path, **dims
        )
        parent, _, leaf = path.rpartition("/")
        group = destination_root.require_group(parent) if parent else destination_root
        reencoded = create_array_from_plan(
            group, name=leaf, contract=contract, plan=plan, fill_value=0
        )
        # The publisher's re-encode path: whole physical row bands.
        unit = plan.shard_shape or plan.chunk_shape
        source = draft[path]
        for start in range(0, n_rows, int(unit[0])):
            stop = min(n_rows, start + int(unit[0]))
            reencoded[start:stop] = np.asarray(source[start:stop])
        assert _stored_files(run_dir / path) == _stored_files(
            tmp_path / "pub.zarr" / path
        ), path

        copy_root = zarr.open_group(str(tmp_path / f"copy_{leaf}.zarr"), mode="w")
        copied = create_array_from_plan(
            copy_root, name=leaf, contract=contract, plan=plan, fill_value=0
        )
        assert (
            core_publication._same_layout_stored_source(
                source, copied, plan, contract
            )
            is not None
        ), path
        result = core_publication._write_physical_units(
            copied, source, plan, contract=contract, physical_unit_workers=2
        )
        assert result["same_layout_stored_unit_copy_count"] == len(
            range(0, n_rows, int(unit[0]))
        ) if path == "masks_roi" else result["same_layout_stored_unit_copy_count"] >= 1
        values = np.ascontiguousarray(np.asarray(source[...]))
        assert result["sha256"] == hashlib.sha256(values.view(np.uint8)).hexdigest()


def test_one_row_edit_rewrites_one_shard_and_reencodes_one_inner_chunk(
    tmp_path: Path,
) -> None:
    """The review/edit path (update_rows_by_chunk) on the published masks_roi.

    Cost stated explicitly: a one-row, one-component edit reads and re-encodes
    one inner chunk (8 rows of one component) and rewrites that component's
    whole shard object (1824 rows in production, small when compressed);
    other shards and other components' shards are untouched.  The historical
    256-row chunk layout decoded and re-encoded 256 rows per edit.
    """

    n_rows, channels = 40, 2
    dims = dict(n_rois=n_rows, n_channels=channels, roi_height=_ROI, roi_width=_ROI)
    contract, plan = storage.published_subject_mask_array_layout(
        _KIND, "masks_roi", **dims
    )
    plan = replace(
        plan,
        chunk_shape=(_SMALL_INNER_ROWS, 1, _ROI, _ROI),
        shard_shape=(_SMALL_SHARD_ROWS, 1, _ROI, _ROI),
    )
    group = zarr.open_group(str(tmp_path / "edit.zarr"), mode="w")
    masks = create_array_from_plan(
        group, name="masks_roi", contract=contract, plan=plan, fill_value=0
    )
    rng = np.random.default_rng(11)
    values = (rng.random((n_rows, channels, _ROI, _ROI)) > 0.7).astype(np.uint8)
    masks[...] = values
    array_dir = tmp_path / "edit.zarr" / "masks_roi"
    before = _stored_files(array_dir)

    reads: list[tuple] = []
    original_getitem = zarr.Array.__getitem__

    def counting_getitem(self, key):  # type: ignore[no-untyped-def]
        reads.append(key)
        return original_getitem(self, key)

    edited_row = 21
    new_mask = np.zeros((_ROI, _ROI), dtype=np.uint8)
    new_mask[2:5, 2:5] = 1
    zarr.Array.__getitem__ = counting_getitem  # type: ignore[method-assign]
    try:
        reopened = zarr.open_array(str(array_dir), mode="r+")
        assert int(reopened.chunks[0]) == _SMALL_INNER_ROWS
        update_rows_by_chunk(reopened, [edited_row], [new_mask], tail_index=(1,))
    finally:
        zarr.Array.__getitem__ = original_getitem  # type: ignore[method-assign]
    assert len(reads) == 1
    read_rows = reads[0][0]
    assert (read_rows.start, read_rows.stop) == (16, 24)

    after = _stored_files(array_dir)
    changed = sorted(key for key in before if before[key] != after.get(key))
    assert changed == ["c/1/1/0/0"]
    expected = values.copy()
    expected[edited_row, 1] = new_mask
    assert np.array_equal(np.asarray(zarr.open_array(str(array_dir))[...]), expected)

    # The rewritten shard equals a fresh whole-shard encode of the same values.
    fresh_group = zarr.open_group(str(tmp_path / "fresh.zarr"), mode="w")
    fresh = create_array_from_plan(
        fresh_group, name="masks_roi", contract=contract, plan=plan, fill_value=0
    )
    fresh[...] = expected
    assert _stored_files(tmp_path / "fresh.zarr" / "masks_roi") == after


def _stored_object_counts(run_dir: Path) -> dict[str, int]:
    counts = {}
    for path in _array_paths(run_dir):
        counts[path] = sum(
            1
            for item in (run_dir / path).rglob("*")
            if item.is_file() and item.name != "zarr.json"
        )
    return counts


def test_published_draft_stores_every_other_array_as_one_shard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Non-publishable draft arrays: one stored object each, same values.

    600 rows spans several historical 256-row (reason, eye geometry) and
    sampled-contour chunks, so the explicit draft has many files per array.
    """

    _patch_provenance(monkeypatch)
    _small_shard_layout(monkeypatch)
    n_rows = 600
    zarr_path = tmp_path / "files.zarr"
    root = _build_root(zarr_path, n_rows, seed=5)
    common = dict(
        subject_run="subject_probs_001",
        components=("subject_body", "eye_left", "eye_right", "swim_bladder"),
        chunk_size=64,
        write_component_contours=False,
        write_sampled_component_contours=True,
        sampled_contour_row_chunk=128,
        execution_backend="process_shards",
        num_workers=2,
    )
    mod.finalize_subject_mask_run(
        root,
        zarr_path=zarr_path,
        refined_run="explicit",
        dense_mask_layout=REFINED_MASKS_LAYOUT_EXPLICIT,
        **common,
    )
    mod.finalize_subject_mask_run(
        root,
        zarr_path=zarr_path,
        refined_run="published",
        dense_mask_layout=REFINED_MASKS_LAYOUT_PUBLISHED,
        **common,
    )
    explicit_dir = zarr_path / "refined_subject_masks_runs" / "explicit"
    published_dir = zarr_path / "refined_subject_masks_runs" / "published"
    explicit_counts = _stored_object_counts(explicit_dir)
    published_counts = _stored_object_counts(published_dir)
    assert set(explicit_counts) == set(published_counts)
    assert explicit_counts["components/subject_body/reason_bytes"] > 1
    assert explicit_counts["components/eye_left/geometry/ellipse_params"] > 1
    assert explicit_counts["components/subject_body/sampled_contours/points_xy"] > 1
    for path, count in published_counts.items():
        if path == "masks_roi":
            # One shard per (band, component): 600 rows / 16-row bands.
            assert count <= 38 * 4, count
            continue
        assert count <= 1, (path, count)
    # masks_roi is excluded: the test grid's 16-row bands are smaller than
    # the explicit 128-row chunks (production bands are 1824 rows).
    assert sum(v for k, v in published_counts.items() if k != "masks_roi") < sum(
        v for k, v in explicit_counts.items() if k != "masks_roi"
    )

    explicit = root["refined_subject_masks_runs/explicit"]
    published = root["refined_subject_masks_runs/published"]
    for path in published_counts:
        left = np.asarray(explicit[path][...])
        right = np.asarray(published[path][...])
        assert left.dtype == right.dtype, path
        assert left.tobytes() == right.tobytes(), path
        declaration = json.loads((published_dir / path / "zarr.json").read_text())
        explicit_declaration = json.loads(
            (explicit_dir / path / "zarr.json").read_text()
        )
        if published_counts[path] and path not in publishable_subject_mask_array_paths(
            _KIND
        ):
            # Inner chunk (the edit unit) is the historical chunk.
            codec = declaration["codecs"][0]
            assert codec["name"] == "sharding_indexed", path
            assert codec["configuration"]["chunk_shape"] == (
                explicit_declaration["chunk_grid"]["configuration"]["chunk_shape"]
            ), path
    # The explicit draft writes no sharding codec anywhere.
    for path in explicit_counts:
        declaration = json.loads((explicit_dir / path / "zarr.json").read_text())
        assert declaration["codecs"][0]["name"] != "sharding_indexed", path
