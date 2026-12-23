"""Verified pixel reader for the eye-geometry stage.

Every store here is a small real Zarr archive with real flat ROI caches.  The
acquisition crop "videos" are synthetic (``.npy`` luma frames at the recorded
member paths, stat identity checked by ``CropImageSource`` as for real media)
and are read by ``SyntheticLumaFrameReader`` injected through
``acquisition_crop_reader_factory``; it declares the injected-reader decode
backend.  Pixels otherwise go through ``CropImageSource`` exactly as in
production.  The production decoder (``CropImageSource``'s PyNvVC reader) is
exercised here only with ``PynvvcLumaRgbReader`` replaced by an in-memory fake
(no GPU); the real decode has one ``gpu``-marked test in
``test_eye_geometry_parallel_apply.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.shared.crop_image_source as crop_mod
import fisheye.shared.eye_geometry_pixel_source as pix_mod
from fisheye.shared.eye_geometry_pixel_source import (
    PIXEL_SOURCE_ACQUISITION_CROP_VIDEO,
    PIXEL_SOURCE_FLAT_ROI_CACHE,
    TRACE_RAW_RECEIPT_WORKERS,
    TRACE_REFINED_IDENTITY,
    TRACE_REFINED_RECEIPT_WORKERS,
    TRACE_SHARD_RUN_PATHS_ATTR,
    EyeGeometryPixelDigestMismatchError,
    EyeGeometryPixelReader,
    EyeGeometryPixelSourceError,
    EyeGeometryPixelVerificationError,
    resolve_refined_run_from_bundle,
    roi_in_frame_mask,
)
from fisheye.shared.eye_geometry_run_contract import (
    DECODE_BACKEND_INJECTED_FRAME_READER,
    DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA,
    UNVERIFIED_MASK_RUN_DIGEST_SCOPE_NOT_TRACED,
    UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST,
)
from fisheye.shared.flat_roi_cache import FlatRoiCacheArray
from fisheye.shared.hybrid_crop_provider import HYBRID_CROP_RUN_SCHEMA_ID
from fisheye.shared.roi_pixel_contract import (
    SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
    SOURCE_PIXELS_RAW_CAMERA_VIDEO,
    orange_mono_pynvvc_luma_hybrid_pixel_contract,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.subject_mask_attempt import build_subject_mask_scientific_identity
from fisheye.shared.zarr.crop_consumer import build_crop_run_reference
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from tests.unit.fisheye.eye_geometry_synthetic_frames import (
    SyntheticLumaFrameReader,
    UndeclaredLumaFrameReader,
    write_synthetic_video,
)

ROI_H, ROI_W = 8, 12
FRAME_H, FRAME_W = 20, 30
CROP = "crop_hybrid_fixture"
REFINED = "refined_fixture"
FRAMES_PER_MEMBER = 20


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).hexdigest()


def _write_flat_cache(
    directory: Path,
    stem: str,
    *,
    pixels: np.ndarray,
    archive: Path,
    crop_group: Any,
    contract: dict[str, Any],
    reference: dict[str, Any] | None = None,
) -> Path:
    bin_path = directory / f"{stem}.flat_roi_cache.bin"
    bin_path.write_bytes(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes())
    manifest_path = directory / f"{stem}.flat_roi_cache.json"
    manifest = {
        "schema": "palette_roi_cache_flat_bin_v1",
        "layout": "flat_bin_v1",
        "cache_complete": True,
        "cache_key": stem,
        "manifest_path": str(manifest_path),
        "source": {
            "archive_path": str(archive),
            "crop_run_name": CROP,
            "crop_run_reference": reference or build_crop_run_reference(crop_group, run_id=CROP),
        },
        "array": {
            "bin_path": bin_path.name,
            "dtype": "uint8",
            "shape": list(pixels.shape),
            "order": "C",
            "total_bytes": int(pixels.size),
            "sha256": _sha(pixels),
        },
        "builder": {"pixel_contract": contract, "pixel_contract_name": contract["name"]},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def _reseal_flat_cache(manifest_path: Path, pixels: np.ndarray) -> None:
    manifest = json.loads(manifest_path.read_text())
    (manifest_path.parent / manifest["array"]["bin_path"]).write_bytes(pixels.tobytes())
    manifest["array"]["sha256"] = _sha(pixels)
    manifest_path.write_text(json.dumps(manifest))


@dataclass
class Store:
    path: Path
    root: Any
    pixels: np.ndarray  # expected ROI pixels in crop-row order
    origins: np.ndarray
    keys: np.ndarray
    supplemental_manifest: Path
    shard_paths: list[str] = field(default_factory=list)
    shard_bounds: list[tuple[int, int]] = field(default_factory=list)

    def open(self, **kwargs: Any) -> EyeGeometryPixelReader:
        kwargs.setdefault("refined_run_name", REFINED)
        kwargs.setdefault("acquisition_crop_reader_factory", SyntheticLumaFrameReader)
        return EyeGeometryPixelReader.open(self.root, archive_path=self.path, **kwargs)


def _origins(n: int) -> np.ndarray:
    # Interior rows plus every frame edge and corner (frame 20 x 30, ROI 8 x 12).
    special = [(-3, -2), (25, -4), (-5, 16), (24, 15), (10, -7), (-9, 6), (20, 14), (5, 5)]
    rows = [special[i % len(special)] if i % 3 == 0 else (4 + i % 7, 3 + i % 5) for i in range(n)]
    return np.asarray(rows, dtype=np.int32)


def build_store(
    tmp_path: Path,
    *,
    shard_sizes: tuple[int, ...] = (7, 6, 5),
    multi_shard: bool = True,
    record_digest: bool = True,
    seed: int = 0,
) -> Store:
    rng = np.random.default_rng(seed)
    n = sum(shard_sizes)
    archive = tmp_path / "rec_analysis.zarr"
    root = zarr.open_group(str(archive), mode="w")
    origins = _origins(n)
    in_frame = roi_in_frame_mask(origins, (ROI_H, ROI_W), (FRAME_H, FRAME_W))
    keys = (np.arange(n, dtype=np.uint64) * np.uint64(7) + np.uint64(1001))

    # Two acquisition crop-video members; rows 3 and 11 are hybrid supplemental rows.
    kind = np.zeros(n, np.int8)
    kind[[3, 11]] = 1
    member = np.where(np.arange(n) < n // 2, 0, 1).astype(np.int32)
    video_frame = np.full(n, -1, np.int64)
    supplemental_row = np.full(n, -1, np.int64)
    frames = [rng.integers(1, 256, (FRAMES_PER_MEMBER, ROI_H, ROI_W), dtype=np.uint8) for _ in range(2)]
    pixels = np.zeros((n, ROI_H, ROI_W), np.uint8)
    supplemental_pixels = []
    counters = [0, 0]
    for row in range(n):
        if kind[row]:
            supplemental_row[row] = len(supplemental_pixels)
            value = rng.integers(1, 256, (ROI_H, ROI_W), dtype=np.uint8) * in_frame[row]
            supplemental_pixels.append(value)
            pixels[row] = value
            continue
        m = int(member[row])
        video_frame[row] = counters[m]
        frames[m][counters[m]] *= in_frame[row]  # zero padding outside the frame
        pixels[row] = frames[m][counters[m]]
        counters[m] += 2  # skip a frame: crop-video frames need not be consecutive
    members = []
    for m in range(2):
        video = tmp_path / f"clip_{m}_crop.synthetic.npy"
        write_synthetic_video(video, frames[m])
        members.append(
            {
                "member_index": m,
                "crop_video": {
                    "path": str(video),
                    "size_bytes": video.stat().st_size,
                    "mtime_ns": video.stat().st_mtime_ns,
                },
            }
        )

    crop = root.require_group(f"crop_runs/{CROP}")
    authority = {"authority": "fixture", "height": FRAME_H, "width": FRAME_W}
    record = {
        "schema_id": "palette.roi_pixel_provider_record.v1",
        "schema_version": 1,
        "crop_run": CROP,
        "frame_shape_authority": authority,
        "frame_shape": [FRAME_H, FRAME_W],
    }
    crop.attrs.update(
        {
            "schema_id": HYBRID_CROP_RUN_SCHEMA_ID,
            "crop_storage_mode": "geometry_only",
            "source_pixels": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
            "roi_pixel_provider": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
            "roi_pixel_contract": orange_mono_pynvvc_luma_hybrid_pixel_contract(),
            "roi_size": [ROI_H, ROI_W],
            "source_media_profile": "rolling_clip_collection_v1",
            "source_media_members": members,
            "provider_record": record,
            "provider_record_sha256": canonical_json_sha256(record),
            "source_full_frame_shape_authority": authority,
            "crop_signature": "fixture-signature",
            "crop_revision": 1,
        }
    )
    for name, values in {
        "instance_key": keys,
        "frame_indices": np.arange(n, dtype=np.int64),
        "roi_coordinates_full": origins,
        "source_crop_video_frame_indices": video_frame,
        "source_crop_video_member_indices": member,
        "source_pixel_kind_codes": kind,
        "supplemental_cache_row_indices": supplemental_row,
    }.items():
        crop.create_array(name, data=values)
    supplemental_manifest = _write_flat_cache(
        tmp_path,
        "supplemental",
        pixels=np.stack(supplemental_pixels),
        archive=archive,
        crop_group=crop,
        contract=orange_mono_pynvvc_luma_pixel_contract(source_pixels=SOURCE_PIXELS_RAW_CAMERA_VIDEO),
    )
    crop.attrs["supplemental_roi_cache_manifest"] = str(supplemental_manifest)

    sizes = shard_sizes if multi_shard else (n,)
    bounds, start = [], 0
    for size in sizes:
        bounds.append((start, start + size))
        start += size
    store = Store(archive, root, pixels, origins, keys, supplemental_manifest)
    workers = []
    for index, (lo, hi) in enumerate(bounds):
        path = f"subject_mask_shard_runs/shard_{index:02d}"
        identity = _write_shard(root, path, lo, hi, store, record_digest=record_digest)
        store.shard_paths.append(path)
        store.shard_bounds.append((lo, hi))
        workers.append((lo, hi, path, identity))
    _write_refined(root, archive, store, workers, multi_shard=multi_shard)
    return store


def _write_shard(root: Any, path: str, lo: int, hi: int, store: Store, *, record_digest: bool) -> dict:
    shard = root.require_group(path)
    shard.create_array("instance_key", data=store.keys[lo:hi])
    shard.create_array("source_crop_row_ids", data=np.arange(lo, hi, dtype=np.int64))
    digest = _sha(store.pixels[lo:hi])
    pixels: dict[str, Any] = {
        "decoded_shape": [hi - lo, ROI_H, ROI_W],
        "pixel_contract": orange_mono_pynvvc_luma_hybrid_pixel_contract(),
    }
    if record_digest:
        pixels["decoded_pixels_sha256"] = digest
    identity = build_subject_mask_scientific_identity(
        stage_kind="raw_subject_mask",
        model={"role": "fixture"},
        crop={"run_id": CROP},
        pixels=pixels,
        row_identity={"row_count": hi - lo},
        inference_contract={"segmenter": "fixture"},
        schema_version=1,
    )
    shard.attrs.update({"subject_mask_scientific_identity": identity, "source_crop_run": CROP})
    if record_digest:
        shard.attrs["source_roi_pixels_sha256"] = digest
    return identity


def _refined_identity(path: str, digest: str) -> dict:
    return build_subject_mask_scientific_identity(
        stage_kind="refined_subject_mask",
        model={"role": "deterministic_refinement_policy"},
        crop={"run_id": CROP},
        pixels={"source_input_binding": {"run_path": path, "scientific_identity_digest": digest}},
        row_identity={},
        inference_contract={"method": "fixture"},
        schema_version=1,
    )


def _write_refined(root: Any, archive: Path, store: Store, workers: list, *, multi_shard: bool) -> None:
    n = store.keys.size
    refined = root.require_group(f"refined_subject_masks_runs/{REFINED}")
    xywh = np.column_stack([store.origins, np.tile([ROI_W, ROI_H], (n, 1))]).astype(np.float32)
    refined.create_array("instance_key", data=store.keys)
    refined.create_array("source_crop_row_ids", data=np.arange(n, dtype=np.int64))
    refined.create_array("source_crop_xywh", data=xywh)
    refined.create_array("masks_roi", shape=(n, 4, ROI_H, ROI_W), dtype="uint8", chunks=(n, 4, ROI_H, ROI_W))
    if not multi_shard:
        lo, hi, path, identity = workers[0]
        refined.attrs["subject_mask_scientific_identity"] = _refined_identity(path, identity["digest"])
        return
    receipt_workers = [
        {
            "global_row_interval": {"start_row": lo, "stop_row": hi},
            "run_path": f"refined_subject_masks_runs/{REFINED}",
            "scientific_identity": _refined_identity(path, identity["digest"]),
        }
        for lo, hi, path, identity in workers
    ]
    _bind_receipt(archive, refined, f"refined_subject_masks_runs/{REFINED}", receipt_workers)


def _bind_receipt(archive: Path, group: Any, run_path: str, workers: list) -> None:
    receipt_payload = {
        "semantic_coverage": {"unit_count": 1},
        "arrays": {},
        "producer_evidence": {"workers": workers},
    }
    receipt = {"payload": receipt_payload, "payload_digest": canonical_json_sha256(receipt_payload)}
    relative = f"{run_path}/source_validation_receipt.json"
    data = json.dumps(receipt).encode()
    (archive / relative).write_bytes(data)
    payload = {
        "source": {
            "validation_receipt": {
                "schema_id": "palette.subject_mask.source_validation_receipt",
                "schema_version": 2,
                "payload_digest": receipt["payload_digest"],
                "relative_path": relative,
                "document_sha256": hashlib.sha256(data).hexdigest(),
                "storage": "strict_json_sidecar_v1",
                "semantic_unit_count": 1,
                "array_count": 0,
            }
        }
    }
    group.attrs["run_manifest"] = {"payload": payload, "payload_digest": canonical_json_sha256(payload)}


def _serve_all(reader: EyeGeometryPixelReader, block: int = 5) -> np.ndarray:
    return np.concatenate([part.pixels for part in reader.iter_blocks(0, reader.row_count, block)])


# ---------------------------------------------------------------------------
# Digests reproduce inference's
# ---------------------------------------------------------------------------


def test_whole_recording_unit_reproduces_recorded_digest(tmp_path: Path) -> None:
    store = build_store(tmp_path, multi_shard=False)
    with store.open() as reader:
        assert reader.pixel_source_kind == PIXEL_SOURCE_ACQUISITION_CROP_VIDEO
        assert reader.decode_backend == DECODE_BACKEND_INJECTED_FRAME_READER
        assert [s.trace for s in reader.scopes] == [TRACE_REFINED_IDENTITY]
        served = _serve_all(reader, block=4)
        np.testing.assert_array_equal(served, store.pixels)
        assert reader.padding_nonzero_rows == 0
        result = reader.result()
        binding = reader.pixel_source_binding()
    assert result.unverified_reason is None
    assert result.comparisons == (
        {
            "row_start": 0,
            "row_stop": 18,
            "mask_run_path": store.shard_paths[0],
            "mask_run_recorded_pixels_sha256": _sha(store.pixels),
            "consumed_pixels_sha256": _sha(store.pixels),
        },
    )
    assert binding["pixels_verified"] is True
    assert binding["pixel_contract_name"] == "orange_mono_pynvvc_luma_hybrid_uint8_v1"
    assert binding["crop_run_reference"]["run_id"] == CROP


def test_multi_shard_refined_run_maps_onto_per_shard_digests(tmp_path: Path) -> None:
    store = build_store(tmp_path, shard_sizes=(7, 6, 5))
    with store.open() as reader:
        assert [(s.row_start, s.row_stop) for s in reader.scopes] == store.shard_bounds
        assert {s.trace for s in reader.scopes} == {TRACE_REFINED_RECEIPT_WORKERS}
        served = _serve_all(reader, block=5)  # blocks straddle every shard boundary
        comparisons = reader.result().comparisons
        binding = reader.pixel_source_binding()
    np.testing.assert_array_equal(served, store.pixels)
    assert [c["mask_run_path"] for c in comparisons] == store.shard_paths
    for comparison, (lo, hi) in zip(comparisons, store.shard_bounds):
        assert comparison["consumed_pixels_sha256"] == _sha(store.pixels[lo:hi])
        assert comparison["consumed_pixels_sha256"] == comparison["mask_run_recorded_pixels_sha256"]
    assert binding["pixels_verified"] is True


def test_assembled_raw_run_without_digest_expands_to_its_receipt_workers(tmp_path: Path) -> None:
    store = build_store(tmp_path, shard_sizes=(10, 8))
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    raw = store.root.require_group("subject_mask_runs/assembled")
    workers = [
        {
            "global_row_interval": {"start_row": lo, "stop_row": hi},
            "run_path": path,
            "scientific_identity": dict(store.root[path].attrs["subject_mask_scientific_identity"]),
        }
        for (lo, hi), path in zip(store.shard_bounds, store.shard_paths)
    ]
    _bind_receipt(store.path, raw, "subject_mask_runs/assembled", workers)
    del refined.attrs["run_manifest"]
    refined.attrs["source_subject_mask_run"] = "assembled"
    with store.open() as reader:
        assert {s.trace for s in reader.scopes} == {TRACE_RAW_RECEIPT_WORKERS}
        _serve_all(reader)
        assert reader.result().unverified_reason is None


# ---------------------------------------------------------------------------
# Flat ROI cache path and its refusals
# ---------------------------------------------------------------------------


def _main_cache(store: Store, tmp_path: Path, **kwargs: Any) -> Path:
    return _write_flat_cache(
        tmp_path,
        "main",
        pixels=store.pixels,
        archive=store.path,
        crop_group=store.root[f"crop_runs/{CROP}"],
        contract=orange_mono_pynvvc_luma_hybrid_pixel_contract(),
        **kwargs,
    )


def test_flat_cache_is_preferred_and_reads_only_requested_rows(tmp_path: Path, monkeypatch) -> None:
    store = build_store(tmp_path)
    manifest = _main_cache(store, tmp_path)
    requested: list[np.ndarray] = []
    original = FlatRoiCacheArray.__getitem__

    def spy(self, key):  # noqa: ANN001
        requested.append(np.asarray(key).copy())
        return original(self, key)

    monkeypatch.setattr(FlatRoiCacheArray, "__getitem__", spy)
    with store.open(flat_roi_cache_manifests=[manifest]) as reader:
        assert reader.pixel_source_kind == PIXEL_SOURCE_FLAT_ROI_CACHE
        assert reader.describe()["flat_roi_cache_payload_verification"]["sha256"] == _sha(store.pixels)
        part = reader.read_rows(0, 7)
        np.testing.assert_array_equal(requested[-1], np.arange(0, 7))
        np.testing.assert_array_equal(part.pixels, store.pixels[:7])
        np.testing.assert_array_equal(np.concatenate(requested), np.arange(0, 7))


def test_inference_cache_is_discovered_from_the_mask_run(tmp_path: Path) -> None:
    store = build_store(tmp_path, multi_shard=False)
    manifest = _main_cache(store, tmp_path)
    store.root[store.shard_paths[0]].attrs["source_roi_cache_canonical_path"] = str(manifest)
    with store.open() as reader:
        assert reader.pixel_source_kind == PIXEL_SOURCE_FLAT_ROI_CACHE
        _serve_all(reader)
        assert reader.result().unverified_reason is None


def test_tampered_flat_cache_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    manifest = _main_cache(store, tmp_path)
    payload = manifest.parent / "main.flat_roi_cache.bin"
    data = bytearray(payload.read_bytes())
    data[100] ^= 0x01
    payload.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        store.open(flat_roi_cache_manifests=[manifest])


def test_flat_cache_of_a_different_crop_run_identity_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    reference = dict(build_crop_run_reference(store.root[f"crop_runs/{CROP}"], run_id=CROP))
    reference["crop_revision"] = 2
    manifest = _main_cache(store, tmp_path, reference=reference)
    with pytest.raises(EyeGeometryPixelSourceError, match="crop run reference"):
        store.open(flat_roi_cache_manifests=[manifest])


def test_explicit_flat_cache_of_another_crop_run_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    manifest = _main_cache(store, tmp_path)
    document = json.loads(manifest.read_text())
    document["source"]["crop_run_name"] = "crop_other"
    manifest.write_text(json.dumps(document))
    with pytest.raises(EyeGeometryPixelSourceError, match="not the pixel crop"):
        store.open(flat_roi_cache_manifests=[manifest])


def test_flat_cache_of_another_archive_is_refused_by_the_existing_check(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    manifest = _main_cache(store, tmp_path)
    document = json.loads(manifest.read_text())
    document["source"]["archive_path"] = str(tmp_path / "other_analysis.zarr")
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="archive mismatch"):
        store.open(flat_roi_cache_manifests=[manifest])


# ---------------------------------------------------------------------------
# Verification failures
# ---------------------------------------------------------------------------


def test_one_pixel_change_raises_digest_mismatch(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    manifest = _main_cache(store, tmp_path)
    changed = store.pixels.copy()
    changed[8, 4, 5] ^= 0x01  # shard 1 (rows 7-13); re-sealed, so the cache itself is "valid"
    _reseal_flat_cache(manifest, changed)
    with store.open(flat_roi_cache_manifests=[manifest]) as reader:
        reader.read_rows(0, 7)
        reader.read_rows(7, 10)
        with pytest.raises(EyeGeometryPixelDigestMismatchError, match="shard_01"):
            reader.read_rows(10, 13)
        with pytest.raises(EyeGeometryPixelVerificationError, match="digest mismatch"):
            reader.result()


def test_rows_out_of_order_twice_or_with_gaps_fail_loudly(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    with store.open() as reader:
        reader.read_rows(0, 3)
        with pytest.raises(EyeGeometryPixelVerificationError, match="gap"):
            reader.read_rows(4, 6)
    with store.open() as reader:
        reader.read_rows(0, 3)
        with pytest.raises(EyeGeometryPixelVerificationError, match="out of order or twice"):
            reader.read_rows(2, 5)
    with store.open() as reader:
        reader.read_rows(0, 7)  # completes shard 0
        with pytest.raises(EyeGeometryPixelVerificationError, match="again after the scope completed"):
            reader.read_rows(6, 8)
    with store.open() as reader:
        reader.read_rows(0, 5)
        with pytest.raises(EyeGeometryPixelVerificationError, match="only 5/7 rows served"):
            reader.result()


def test_block_size_is_bounded(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    with store.open(max_block_rows=4) as reader:
        with pytest.raises(ValueError, match="max_block_rows"):
            reader.read_rows(0, 5)


# ---------------------------------------------------------------------------
# Unverified and unavailable paths
# ---------------------------------------------------------------------------


def test_mask_runs_without_digest_are_read_but_labelled_unverified(tmp_path: Path) -> None:
    store = build_store(tmp_path, record_digest=False)
    with store.open() as reader:
        np.testing.assert_array_equal(_serve_all(reader), store.pixels)
        result = reader.result()
        binding = reader.pixel_source_binding()
    assert result.unverified_reason == UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST
    assert all(c["mask_run_recorded_pixels_sha256"] is None for c in result.comparisons)
    assert binding["pixels_verified"] is False


def test_pre_digest_mask_runs_are_traced_by_shard_list_and_labelled_unverified(tmp_path: Path) -> None:
    store = build_store(tmp_path, shard_sizes=(7, 6, 5), record_digest=False)
    for path in store.shard_paths:
        del store.root[path].attrs["subject_mask_scientific_identity"]
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    del refined.attrs["run_manifest"]
    refined.attrs["source_subject_mask_shard_run_paths"] = list(reversed(store.shard_paths))
    with store.open() as reader:
        assert [(s.row_start, s.row_stop) for s in reader.scopes] == store.shard_bounds
        assert {s.trace for s in reader.scopes} == {TRACE_SHARD_RUN_PATHS_ATTR}
        np.testing.assert_array_equal(_serve_all(reader), store.pixels)
        assert reader.result().unverified_reason == UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST


def test_untraceable_digest_scope_is_labelled_not_traced(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    shard = store.root[store.shard_paths[1]]
    shard["instance_key"][...] = store.keys[7:13][::-1]
    with store.open() as reader:
        scope = reader.scopes[1]
        assert scope.traced is False and scope.recorded_pixels_sha256 is None
        assert "instance_key" in scope.trace_detail
        _serve_all(reader)
        result = reader.result()
    assert result.unverified_reason == UNVERIFIED_MASK_RUN_DIGEST_SCOPE_NOT_TRACED
    assert result.comparisons[0]["mask_run_recorded_pixels_sha256"] is not None


def test_wrong_bound_mask_identity_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path, multi_shard=False)
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    refined.attrs["subject_mask_scientific_identity"] = _refined_identity(store.shard_paths[0], "0" * 64)
    with pytest.raises(EyeGeometryPixelSourceError, match="not the bound source"):
        store.open()


def test_missing_supplemental_cache_reports_rows_unavailable(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    store.supplemental_manifest.unlink()
    with store.open() as reader:
        assert reader.pixel_source_kind == "unavailable"
        assert not reader.row_availability(0, 18).any()
        part = reader.read_rows(0, 4)
        assert not part.available.any()
        assert part.unavailable_reason[0].startswith("pixel_source_open_failed")
        assert not part.pixels.any()
        np.testing.assert_array_equal(part.in_frame, roi_in_frame_mask(store.origins[:4], (ROI_H, ROI_W), (FRAME_H, FRAME_W)))
        with pytest.raises(EyeGeometryPixelVerificationError, match="unavailable"):
            reader.result()


def test_crop_without_acquisition_video_is_unavailable_not_decoded(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    del store.root[f"crop_runs/{CROP}"]["source_crop_video_frame_indices"]
    with store.open() as reader:
        assert reader.unavailable_reason == "pixel_source_requires_full_frame_gpu_decode"
        assert not reader.read_rows(0, 2).available.any()


def test_tampered_supplemental_cache_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    manifest = json.loads(store.supplemental_manifest.read_text())
    payload = store.supplemental_manifest.parent / manifest["array"]["bin_path"]
    payload.write_bytes(bytes([b ^ 1 for b in payload.read_bytes()]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        store.open()


def test_placement_disagreement_with_refined_run_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    xywh = np.asarray(refined["source_crop_xywh"][:])
    xywh[2, 0] += 1
    refined["source_crop_xywh"][...] = xywh
    with store.open() as reader:
        with pytest.raises(EyeGeometryPixelSourceError, match="placement"):
            reader.read_rows(0, 3)


def test_bundle_resolves_its_refined_member(tmp_path: Path, monkeypatch) -> None:
    store = build_store(tmp_path, multi_shard=False)
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    refined.attrs["run_manifest"] = {"payload": {}, "payload_digest": "a" * 64}
    bundle = store.root.require_group("subject_mask_bundle_runs/bundle_fixture")
    bundle.attrs["run_manifest"] = {
        "payload": {
            "members": {
                "refined": {
                    "run_path": f"refined_subject_masks_runs/{REFINED}",
                    "manifest_payload_digest": "a" * 64,
                }
            }
        }
    }
    monkeypatch.setattr(pix_mod, "validate_subject_mask_bundle_manifest", lambda _m: ())
    assert resolve_refined_run_from_bundle(store.root, "bundle_fixture") == REFINED
    refined.attrs["run_manifest"] = {"payload": {}, "payload_digest": "b" * 64}
    with pytest.raises(EyeGeometryPixelSourceError, match="differs"):
        resolve_refined_run_from_bundle(store.root, "bundle_fixture")


# ---------------------------------------------------------------------------
# in_frame, the default PyNvVC reader and injected readers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "origin",
    [(0, 0), (-1, 0), (0, -1), (-1, -1), (2, 1), (1, 2), (2, 2), (-1, 2), (2, -1), (-5, -5), (4, 4)],
    ids=["inside", "left", "top", "top_left", "right", "bottom", "bottom_right", "bottom_left", "top_right", "off_tl", "off_br"],
)
def test_in_frame_matches_the_zero_padding_convention(origin: tuple[int, int]) -> None:
    frame = np.full((4, 5), 255, np.uint8)  # frame 4 high x 5 wide, ROI 3 x 4
    padded = crop_mod._crop_from_top_left(frame, origin, (3, 4))
    mask = roi_in_frame_mask(np.asarray([origin]), (3, 4), (4, 5))[0]
    np.testing.assert_array_equal(mask, padded == 255)


def test_in_frame_explicit_edges() -> None:
    mask = roi_in_frame_mask(np.asarray([[-1, -2], [3, 2]]), (3, 4), (4, 5))
    np.testing.assert_array_equal(
        mask[0], [[False] * 4, [False] * 4, [False, True, True, True]]
    )
    np.testing.assert_array_equal(
        mask[1], [[True, True, False, False], [True, True, False, False], [False] * 4]
    )


class _FakePynvvcLumaReader:
    """In-memory stand-in for ``PynvvcLumaRgbReader`` (no GPU): NV12-shaped frames."""

    opened: list[Path] = []

    def __init__(self, video_path: Path, *, start_frame: int = 0, gpu_id: int = 0) -> None:
        assert start_frame == 0 and gpu_id == 0
        self.frames = np.load(video_path, allow_pickle=False)
        self.source_height, self.source_width = (int(v) for v in self.frames.shape[1:])
        type(self).opened.append(Path(video_path))

    def iter_frames(self):
        chroma = np.full((self.source_height // 2, self.source_width), 128, np.uint8)
        for frame in self.frames:
            yield np.concatenate([frame, chroma])

    def close(self) -> None:
        return None


def test_default_reader_is_the_pipeline_pynvvc_reader_and_opens_no_decoder(tmp_path: Path, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("PyNvVC decoder constructed")

    monkeypatch.setattr(crop_mod, "PynvvcLumaRgbReader", refuse)
    store = build_store(tmp_path)
    # Opening (what plan does) resolves scopes and the source and decodes nothing.
    with store.open(acquisition_crop_reader_factory=None) as reader:
        assert reader.pixel_source_kind == PIXEL_SOURCE_ACQUISITION_CROP_VIDEO
        assert reader.decode_backend == DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA
        assert reader.describe()["decode_backend"] == DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA
        assert reader.row_availability(0, reader.row_count).all()
        # The members are CropImageSource's own sequential PyNvVC readers.
        members = reader._crop.source._acquisition_crop_readers
        assert {type(member).__name__ for member in members.values()} == {"_AcquisitionCropVideoFrameReader"}


def test_default_reader_serves_stored_luma_through_pynvvc_and_verifies(tmp_path: Path, monkeypatch) -> None:
    _FakePynvvcLumaReader.opened = []
    monkeypatch.setattr(crop_mod, "PynvvcLumaRgbReader", _FakePynvvcLumaReader)
    store = build_store(tmp_path)
    with store.open(acquisition_crop_reader_factory=None) as reader:
        np.testing.assert_array_equal(_serve_all(reader, block=4), store.pixels)
        binding = reader.pixel_source_binding()
    assert binding["decode_backend"] == DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA
    assert binding["pixels_verified"] is True
    assert sorted(path.name for path in _FakePynvvcLumaReader.opened) == [
        "clip_0_crop.synthetic.npy",
        "clip_1_crop.synthetic.npy",
    ]


def test_injected_reader_is_recorded_as_injected_and_never_opens_pynvvc(tmp_path: Path, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("PyNvVC decoder constructed")

    monkeypatch.setattr(crop_mod, "PynvvcLumaRgbReader", refuse)
    store = build_store(tmp_path)
    with store.open() as reader:
        _serve_all(reader)
        result = reader.result()
    assert result.unverified_reason is None
    assert result.decode_backend == DECODE_BACKEND_INJECTED_FRAME_READER


@pytest.mark.parametrize(
    "declared",
    [None, DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA, "flat_roi_cache_stored_uint8_bytes_v1", "made_up_v1"],
)
def test_injected_reader_must_declare_an_injected_backend(tmp_path: Path, declared: Any) -> None:
    store = build_store(tmp_path)

    class Declared(SyntheticLumaFrameReader):
        decode_backend = declared  # type: ignore[assignment]

    for factory in (Declared, UndeclaredLumaFrameReader, lambda path: SyntheticLumaFrameReader(path)):
        if factory is UndeclaredLumaFrameReader and declared is not None:
            continue
        with pytest.raises(EyeGeometryPixelSourceError, match="must declare decode_backend"):
            store.open(acquisition_crop_reader_factory=factory)


def test_a_second_reader_per_scope_merges_into_the_same_binding(tmp_path: Path) -> None:
    store = build_store(tmp_path, shard_sizes=(7, 6, 5))
    with store.open() as single:
        _serve_all(single, block=4)
        expected = single.pixel_source_binding()
    with store.open() as driver:
        for index, scope in enumerate(driver.scopes):
            with store.open() as worker:
                for start in range(scope.row_start, scope.row_stop, 4):
                    worker.read_rows(start, min(scope.row_stop, start + 4))
                outcome = worker.scope_outcome(index)
            driver.adopt_scope_outcome(outcome)
            with pytest.raises(EyeGeometryPixelVerificationError, match="already served or adopted"):
                driver.adopt_scope_outcome(outcome)
        assert driver.pixel_source_binding() == expected
    # A partial scope, another scope's outcome and another source are refused.
    with store.open() as driver, store.open() as worker:
        worker.read_rows(0, 3)
        with pytest.raises(EyeGeometryPixelVerificationError, match="only 3/7 rows"):
            driver.adopt_scope_outcome(worker.scope_outcome(0))
        with pytest.raises(EyeGeometryPixelVerificationError, match="traced another scope"):
            driver.adopt_scope_outcome({**worker.scope_outcome(1), "index": 2})
        other_identity = {**worker.scope_outcome(1), "source_identity": {"pixel_crop_run": "other"}}
        with pytest.raises(EyeGeometryPixelVerificationError, match="another pixel source"):
            driver.adopt_scope_outcome(other_identity)


def test_an_adopted_scope_with_another_digest_raises_mismatch(tmp_path: Path) -> None:
    store = build_store(tmp_path, shard_sizes=(7, 6, 5))
    with store.open() as driver, store.open() as worker:
        for start in range(0, 7, 4):
            worker.read_rows(start, min(7, start + 4))
        outcome = {**worker.scope_outcome(0), "consumed_pixels_sha256": "0" * 64}
        with pytest.raises(EyeGeometryPixelDigestMismatchError):
            driver.adopt_scope_outcome(outcome)
        with pytest.raises(EyeGeometryPixelVerificationError, match="digest mismatch"):
            driver.result()


# ---------------------------------------------------------------------------
# Receipt-worker digest evidence, bundle raw-core member, contract agreement
# ---------------------------------------------------------------------------


def _assembled_raw(store: Store, path: str = "subject_mask_runs/assembled") -> Any:
    """An assembled raw run: all rows, no identity or digest, per-shard receipt workers."""

    raw = store.root.require_group(path)
    raw.create_array("instance_key", data=store.keys)
    raw.create_array("source_crop_row_ids", data=np.arange(store.keys.size, dtype=np.int64))
    workers = [
        {
            "global_row_interval": {"start_row": lo, "stop_row": hi},
            "run_path": shard_path,
            "scientific_identity": dict(store.root[shard_path].attrs["subject_mask_scientific_identity"]),
        }
        for (lo, hi), shard_path in zip(store.shard_bounds, store.shard_paths)
    ]
    _bind_receipt(store.path, raw, path, workers)
    return raw


def _drop_shards(store: Store) -> None:
    for shard_path in store.shard_paths:
        del store.root[shard_path]


def _contract_trace(store: Store):
    from fisheye.shared.eye_geometry_run_contract import trace_pixel_digest_scopes

    return trace_pixel_digest_scopes(store.root, REFINED, archive_path=store.path)


def test_assembled_raw_run_names_itself_when_its_inference_runs_are_absent(tmp_path: Path) -> None:
    # Request (a): the per-shard digest is read from the receipt worker whose
    # global_row_interval is the comparison's interval.
    from fisheye.shared.eye_geometry_run_contract import DIGEST_EVIDENCE_RECEIPT_WORKER

    store = build_store(tmp_path, shard_sizes=(10, 8))
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    _assembled_raw(store)
    del refined.attrs["run_manifest"]
    refined.attrs["source_subject_mask_run"] = "assembled"
    _drop_shards(store)
    with store.open() as reader:
        assert {s.trace for s in reader.scopes} == {TRACE_RAW_RECEIPT_WORKERS}
        assert [s.mask_run_path for s in reader.scopes] == ["subject_mask_runs/assembled"] * 2
        assert [(s.mask_row_start, s.mask_row_stop) for s in reader.scopes] == store.shard_bounds
        assert {s.digest_evidence for s in reader.scopes} == {DIGEST_EVIDENCE_RECEIPT_WORKER}
        assert reader.scopes == _contract_trace(store).scopes
        _serve_all(reader)
        result = reader.result()
    assert result.unverified_reason is None
    assert [c["mask_run_recorded_pixels_sha256"] for c in result.comparisons] == [
        _sha(store.pixels[lo:hi]) for lo, hi in store.shard_bounds
    ]


def test_receipt_worker_digest_that_disagrees_with_a_present_shard_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path, shard_sizes=(10, 8))
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    _assembled_raw(store)
    del refined.attrs["run_manifest"]
    refined.attrs["source_subject_mask_run"] = "assembled"
    store.root[store.shard_paths[1]].attrs["source_roi_pixels_sha256"] = "0" * 64
    with pytest.raises(EyeGeometryPixelSourceError, match="inconsistent|differs from the receipt worker"):
        store.open()


def _bundle_like_refined(store: Store) -> None:
    """Refined run without identity: core manifest binds raw_core + receipt workers."""

    raw = _assembled_raw(store, "subject_mask_runs/raw_member")
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    manifest = dict(refined.attrs["run_manifest"])
    payload = dict(manifest["payload"])
    payload["coordinate_dependencies"] = {
        "document": {
            "raw_core": {
                "run_id": "raw_member",
                "manifest_payload_digest": raw.attrs["run_manifest"]["payload_digest"],
            }
        }
    }
    refined.attrs["run_manifest"] = {"payload": payload, "payload_digest": canonical_json_sha256(payload)}


def test_bundle_refined_run_traces_through_its_raw_core_member(tmp_path: Path) -> None:
    # Bundle gap: inference shard runs live outside the recording archive; the
    # refined core manifest's raw_core member carries their digests.
    store = build_store(tmp_path, shard_sizes=(7, 6, 5))
    _bundle_like_refined(store)
    _drop_shards(store)
    with store.open() as reader:
        assert [s.mask_run_path for s in reader.scopes] == ["subject_mask_runs/raw_member"] * 3
        assert [s.source_run_path for s in reader.scopes] == store.shard_paths
        assert reader.scopes == _contract_trace(store).scopes
        assert {s.trace for s in reader.scopes} == {TRACE_RAW_RECEIPT_WORKERS}
        _serve_all(reader)
        assert reader.result().unverified_reason is None


def test_bundle_refined_workers_must_name_the_raw_members_inference_runs(tmp_path: Path) -> None:
    # Request (b): with several comparisons each one is checked against the
    # refined run's own receipt worker (interval and source_input_binding).
    store = build_store(tmp_path, shard_sizes=(7, 6, 5))
    _bundle_like_refined(store)
    raw = store.root["subject_mask_runs/raw_member"]
    workers = [
        {
            "global_row_interval": {"start_row": lo, "stop_row": hi},
            "run_path": path,
            "scientific_identity": dict(store.root[path].attrs["subject_mask_scientific_identity"]),
        }
        for (lo, hi), path in zip(store.shard_bounds, [store.shard_paths[1], store.shard_paths[0], store.shard_paths[2]])
    ]
    _bind_receipt(store.path, raw, "subject_mask_runs/raw_member", workers)
    _bundle_like_refined_rebind(store)
    _drop_shards(store)
    with pytest.raises(EyeGeometryPixelSourceError, match="Refined receipt worker"):
        store.open()


def _bundle_like_refined_rebind(store: Store) -> None:
    refined = store.root[f"refined_subject_masks_runs/{REFINED}"]
    payload = dict(refined.attrs["run_manifest"]["payload"])
    payload["coordinate_dependencies"]["document"]["raw_core"]["manifest_payload_digest"] = store.root[
        "subject_mask_runs/raw_member"
    ].attrs["run_manifest"]["payload_digest"]
    refined.attrs["run_manifest"] = {"payload": payload, "payload_digest": canonical_json_sha256(payload)}


def test_raw_core_member_with_another_manifest_is_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path, shard_sizes=(7, 6, 5))
    _bundle_like_refined(store)
    raw = store.root["subject_mask_runs/raw_member"]
    manifest = dict(raw.attrs["run_manifest"])
    payload = {**manifest["payload"], "changed": True}
    raw.attrs["run_manifest"] = {"payload": payload, "payload_digest": canonical_json_sha256(payload)}
    with pytest.raises(EyeGeometryPixelSourceError, match="differs from the one the refined core manifest binds"):
        store.open()


# ---------------------------------------------------------------------------
# The reader as the producer's pixel provider
# ---------------------------------------------------------------------------


def _context(store: Store):
    from fisheye.shared.eye_geometry_pixel_provider import EyeGeometryPixelSourceContext

    return EyeGeometryPixelSourceContext(
        source_zarr_path=store.path,
        refined_run_name=REFINED,
        refined_run_path=f"refined_subject_masks_runs/{REFINED}",
        subject_mask_bundle_id=None,
        row_count=int(store.keys.size),
        roi_shape_hw=(ROI_H, ROI_W),
    )


def test_reader_provider_serves_scopes_and_binding_inputs(tmp_path: Path) -> None:
    from fisheye.shared.eye_geometry_pixel_provider import EyeGeometryPixelProvider
    from fisheye.shared.eye_geometry_pixel_source import eye_geometry_pixel_reader_provider_factory
    store = build_store(tmp_path, shard_sizes=(7, 6, 5))
    provider = eye_geometry_pixel_reader_provider_factory(
        max_block_rows=4, acquisition_crop_reader_factory=SyntheticLumaFrameReader
    )(_context(store))
    try:
        assert isinstance(provider, EyeGeometryPixelProvider)
        assert provider.comparison_row_ranges() == tuple(store.shard_bounds)
        blocks = [provider.read_rows(lo, min(18, lo + 10)) for lo in range(0, 18, 10)]  # > max_block_rows
        pixels = np.concatenate([b.pixels for b in blocks])
        np.testing.assert_array_equal(pixels, store.pixels)
        inputs = provider.pixel_binding_inputs()
    finally:
        provider.close()
    assert inputs.decode_backend == DECODE_BACKEND_INJECTED_FRAME_READER
    assert inputs.unverified_reason is None
    assert [c["consumed_pixels_sha256"] for c in inputs.comparisons] == [
        _sha(store.pixels[lo:hi]) for lo, hi in store.shard_bounds
    ]


def test_reader_provider_refuses_unservable_rows_with_count_and_reason(tmp_path: Path) -> None:
    from fisheye.shared.eye_geometry_pixel_source import (
        EyeGeometryPixelsUnavailableError,
        eye_geometry_pixel_reader_provider_factory,
    )

    store = build_store(tmp_path)
    store.supplemental_manifest.unlink()
    with pytest.raises(EyeGeometryPixelsUnavailableError, match=r"18 of 18 rows .*pixel_source_open_failed"):
        eye_geometry_pixel_reader_provider_factory()(_context(store))


def test_reader_provider_uses_an_explicit_flat_cache(tmp_path: Path) -> None:
    from fisheye.shared.eye_geometry_pixel_source import eye_geometry_pixel_reader_provider_factory
    from fisheye.shared.eye_geometry_run_contract import DECODE_BACKEND_FLAT_ROI_CACHE

    store = build_store(tmp_path, multi_shard=False)
    cache = _main_cache(store, tmp_path)
    provider = eye_geometry_pixel_reader_provider_factory(flat_roi_cache_manifests=[cache])(_context(store))
    try:
        assert provider.reader.pixel_source_kind == PIXEL_SOURCE_FLAT_ROI_CACHE
        provider.read_rows(0, 18)
        assert provider.pixel_binding_inputs().decode_backend == DECODE_BACKEND_FLAT_ROI_CACHE
    finally:
        provider.close()


# ---------------------------------------------------------------------------
# Flat ROI cache manifests without a payload SHA-256 (plan and apply agree)
# ---------------------------------------------------------------------------


def _set_payload_sha(manifest: Path, value: Any) -> None:
    document = json.loads(manifest.read_text())
    document["array"]["sha256"] = value
    manifest.write_text(json.dumps(document))


def _authentication(reader: EyeGeometryPixelReader) -> list[dict[str, Any]]:
    return reader.describe()["cache_payload_authentication"]


def test_supplement_without_payload_sha_is_proven_by_recorded_scope_digests(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    _set_payload_sha(store.supplemental_manifest, None)
    for verify in (False, True):  # the plan's open and apply's open agree
        with store.open(verify_cache_payload=verify) as reader:
            [entry] = _authentication(reader)
            assert entry["cache_role"] == pix_mod.CACHE_ROLE_HYBRID_SUPPLEMENT
            assert entry["manifest_path"] == str(store.supplemental_manifest.resolve())
            assert entry["payload_sha256_recorded"] is False and entry["payload_sha256_verified"] is False
            # Supplemental rows 3 and 11 lie in shards 0 and 1, both with recorded digests.
            assert entry["rows_served"] == 2 and entry["digest_scopes_holding_rows"] == 2
            assert entry["digest_scopes_holding_rows_without_recorded_digest"] == 0
            assert entry["status"] == pix_mod.CACHE_PAYLOAD_SHA256_ABSENT_COVERED
            np.testing.assert_array_equal(_serve_all(reader), store.pixels)
            assert reader.result().unverified_reason is None


def test_supplement_without_payload_sha_cannot_hide_a_changed_row(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    manifest = json.loads(store.supplemental_manifest.read_text())
    payload = store.supplemental_manifest.parent / manifest["array"]["bin_path"]
    data = bytearray(payload.read_bytes())
    data[5] ^= 0x01  # supplement row 0 = refined row 3, shard 0
    payload.write_bytes(bytes(data))
    _set_payload_sha(store.supplemental_manifest, None)
    with store.open() as reader:
        assert _authentication(reader)[0]["status"] == pix_mod.CACHE_PAYLOAD_SHA256_ABSENT_COVERED
        with pytest.raises(EyeGeometryPixelDigestMismatchError, match="shard_00"):
            reader.read_rows(0, 7)


def test_supplement_without_payload_sha_in_an_unrecorded_scope_is_unproven_not_refused(tmp_path: Path) -> None:
    store = build_store(tmp_path, record_digest=False)
    _set_payload_sha(store.supplemental_manifest, None)
    with store.open() as reader:
        [entry] = _authentication(reader)
        assert entry["status"] == pix_mod.CACHE_PAYLOAD_SHA256_ABSENT_UNPROVEN
        assert entry["digest_scopes_holding_rows_without_recorded_digest"] == 2
        np.testing.assert_array_equal(_serve_all(reader), store.pixels)
        assert reader.result().unverified_reason == UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST
        assert reader.pixel_source_binding()["pixels_verified"] is False


def test_supplement_with_payload_sha_is_verified_at_apply_and_pending_in_plan(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    with store.open(verify_cache_payload=False) as reader:
        assert _authentication(reader)[0]["status"] == pix_mod.CACHE_PAYLOAD_SHA256_PENDING
    with store.open() as reader:
        [entry] = _authentication(reader)
        assert entry["status"] == pix_mod.CACHE_PAYLOAD_SHA256_VERIFIED
        assert entry["payload_sha256_recorded"] is True and entry["payload_sha256_verified"] is True


def test_malformed_payload_sha_is_refused_by_plan_and_apply(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    _set_payload_sha(store.supplemental_manifest, "ABC")
    for verify in (False, True):
        with pytest.raises(EyeGeometryPixelSourceError, match="not lowercase hexadecimal"):
            store.open(verify_cache_payload=verify)


def test_explicit_whole_run_cache_without_payload_sha(tmp_path: Path) -> None:
    for record_digest, status, unverified in (
        (True, pix_mod.CACHE_PAYLOAD_SHA256_ABSENT_COVERED, None),
        (False, pix_mod.CACHE_PAYLOAD_SHA256_ABSENT_UNPROVEN, UNVERIFIED_MASK_RUN_HAS_NO_PIXEL_DIGEST),
    ):
        directory = tmp_path / str(record_digest)
        directory.mkdir()
        store = build_store(directory, record_digest=record_digest)
        manifest = _main_cache(store, directory)
        _set_payload_sha(manifest, None)
        for verify in (False, True):
            with store.open(flat_roi_cache_manifests=[manifest], verify_cache_payload=verify) as reader:
                assert reader.pixel_source_kind == PIXEL_SOURCE_FLAT_ROI_CACHE
                [entry] = _authentication(reader)
                assert entry["cache_role"] == pix_mod.CACHE_ROLE_WHOLE_RUN
                assert entry["rows_served"] == 18 and entry["status"] == status
                np.testing.assert_array_equal(_serve_all(reader), store.pixels)
                assert reader.result().unverified_reason == unverified


def test_scope_status_reports_recorded_and_consumed_digests(tmp_path: Path) -> None:
    store = build_store(tmp_path)
    with store.open() as reader:
        assert [item["rows_served"] for item in reader.scope_status()] == [0, 0, 0]
        reader.read_rows(0, 7)
        first = reader.scope_status()[0]
        assert first["matches"] is True and first["consumed_pixels_sha256"] == _sha(store.pixels[:7])
        assert reader.scope_status()[1]["matches"] is None
