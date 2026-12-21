"""Eye-geometry apply in parallel per digest scope ("per clip").

The fixture is a clipped recording: one acquisition crop-video member and one
mask-inference shard run (one recorded pixel digest) per clip, bound to the
refined run through its receipt-bound source-validation receipt workers, as
on 2026-08-06.  Clip (digest-scope) boundaries are deliberately unaligned
with the producer's write blocks (512 rows here) and compute blocks, one
clip has only two rows, and two clips hold hybrid supplemental rows served
from the crop run's supplemental flat ROI cache.

Crop "videos" are synthetic ``.npy`` luma frames read by
``SyntheticLumaFrameReader`` (injected; declares the injected-reader decode
backend).  Spawned workers import it by name.  The production PyNvVC decode
has one ``gpu``-marked test at the end, which is not part of the non-GPU suite.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_geometry_runs as producer
import fisheye.shared.crop_image_source as crop_mod
import fisheye.shared.eye_geometry_run_contract as contract
from fisheye.shared.eye_geometry_pixel_provider import EyeGeometryPixelSourceContext
from fisheye.shared.eye_geometry_pixel_source import (
    EyeGeometryPixelDigestMismatchError,
    eye_geometry_pixel_reader_provider_factory,
    roi_in_frame_mask,
)
from fisheye.shared.eye_geometry_run_contract import (
    DECODE_BACKEND_FLAT_ROI_CACHE,
    DECODE_BACKEND_INJECTED_FRAME_READER,
    DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA,
    build_refined_source_binding,
    eye_geometry_run_path,
    validate_eye_geometry_run,
)
from fisheye.shared.hybrid_crop_provider import HYBRID_CROP_RUN_SCHEMA_ID
from fisheye.shared.mask_geometry import DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID
from fisheye.shared.mask_store import open_mask_store
from fisheye.shared.roi_pixel_contract import (
    SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
    SOURCE_PIXELS_RAW_CAMERA_VIDEO,
    orange_mono_pynvvc_luma_hybrid_pixel_contract,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.subject_mask_attempt import build_subject_mask_scientific_identity
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
)
from tests.unit.fisheye import eye_geometry_synthetic_frames as frames_mod
from tests.unit.fisheye.eye_geometry_synthetic_frames import (
    CrashingLumaFrameReader,
    SyntheticLumaFrameReader,
    write_synthetic_video,
)
from tests.unit.fisheye.test_eye_geometry_pixel_source import _write_flat_cache

CROP = "crop_hybrid_fixture"  # the flat-cache helper's crop run name
REFINED = "refined_clips"
RUN_NAME = "eye_geometry_2026-12-21_19-00-00"
LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
CLIP_ROWS = (377, 323, 2, 311, 287)  # 1300 rows; boundaries 377, 700, 702, 1013
WRITE_ROWS = 512
COMPUTE_ROWS = 100
COMMIT = "d" * 40


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        producer, "git_identity", lambda: {"git_sha": COMMIT, "git_short_sha": "dddddddd", "git_dirty": False}
    )
    monkeypatch.setattr(contract, "EYE_GEOMETRY_ROWS_PER_SHARD", WRITE_ROWS)

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("A PyNvVC decoder was constructed in a non-GPU test.")

    monkeypatch.setattr(crop_mod, "PynvvcLumaRgbReader", refuse)


# ---------------------------------------------------------------------------
# Clipped recording fixture
# ---------------------------------------------------------------------------


@dataclass
class Recording:
    path: Path
    pixels: np.ndarray
    bounds: list[tuple[int, int]]
    videos: list[Path]


def _disk(shape: tuple[int, int], cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).hexdigest()


def _refined_identity(path: str, digest: str) -> dict[str, Any]:
    return build_subject_mask_scientific_identity(
        stage_kind="refined_subject_mask",
        model={"role": "deterministic_refinement_policy"},
        crop={"run_id": CROP},
        pixels={"source_input_binding": {"run_path": path, "scientific_identity_digest": digest}},
        row_identity={},
        inference_contract={"method": "fixture"},
        schema_version=1,
    )


def build_clipped_recording(
    tmp_path: Path,
    *,
    clip_rows: tuple[int, ...] = CLIP_ROWS,
    roi: tuple[int, int] = (16, 20),
    frame: tuple[int, int] = (48, 64),
    unrecorded_clips: tuple[int, ...] = (),
    supplemental_rows: tuple[int, ...] = (390, 1100),
    seed: int = 4,
    video_writer: Any = None,
) -> Recording:
    """Write the clipped recording.  ``video_writer(path, frames) -> path`` writes one clip video."""

    roi_h, roi_w = roi
    frame_h, frame_w = frame
    n = sum(clip_rows)
    rng = np.random.default_rng(seed)
    archive = tmp_path / "rec" / "analysis.zarr"
    archive.parent.mkdir(parents=True)
    root = zarr.open_group(str(archive), mode="w")
    bounds, start = [], 0
    for size in clip_rows:
        bounds.append((start, start + size))
        start += size
    member = np.concatenate([np.full(size, m, np.int32) for m, size in enumerate(clip_rows)])
    origins = np.asarray(
        [(10 + row % 9, 8 + row % 7) for row in range(n)], dtype=np.int32
    )
    origins[::97] = (-5, 3)  # left edge: zero padding
    origins[50::131] = (frame_w - roi_w + 4, frame_h - roi_h + 3)  # bottom-right edge
    in_frame = roi_in_frame_mask(origins, roi, frame)
    pixels = np.zeros((n, roi_h, roi_w), np.uint8)
    masks = np.zeros((n, len(LABELS), roi_h, roi_w), np.uint8)
    cy, lx, rx = roi_h / 2 - 0.5, roi_w * 0.3, roi_w * 0.68
    for row in range(n):
        jitter = 0.3 * (row % 4)
        image = rng.normal(165.0, 6.0, roi)
        image[_disk(roi, cy + jitter, lx, roi_h * 0.18, roi_w * 0.1 + 0.02 * (row % 5))] -= 90
        image[_disk(roi, cy, rx - jitter, roi_h * 0.15, roi_w * 0.12)] -= 80
        pixels[row] = np.clip(np.rint(image), 1, 255).astype(np.uint8) * in_frame[row]
        masks[row, 0, 2:-2, 2:-2] = 1
        masks[row, 1] = _disk(roi, cy + jitter, lx, roi_h * 0.22, roi_w * 0.14)
        masks[row, 2] = _disk(roi, cy, rx - jitter, roi_h * 0.2, roi_w * 0.15)

    kind = np.zeros(n, np.int8)
    kind[list(supplemental_rows)] = 1
    video_frame = np.full(n, -1, np.int64)
    supplemental_row = np.full(n, -1, np.int64)
    supplemental: list[np.ndarray] = []
    clip_frames: list[list[np.ndarray]] = [[] for _ in clip_rows]
    filler = np.full(roi, 7, np.uint8)
    for row in range(n):
        if kind[row]:
            supplemental_row[row] = len(supplemental)
            supplemental.append(pixels[row])
            continue
        m = int(member[row])
        if row % 5 == 1:
            clip_frames[m].append(filler)  # a frame no row reads: indices need not be consecutive
        video_frame[row] = len(clip_frames[m])
        clip_frames[m].append(pixels[row])
    videos, members = [], []
    for m, frames in enumerate(clip_frames):
        path = tmp_path / f"clip_{m:02d}_crop.synthetic.npy"
        path = (video_writer or write_synthetic_video)(path, np.stack(frames))
        videos.append(path)
        members.append(
            {
                "member_index": m,
                "crop_video": {"path": str(path), "size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns},
            }
        )
    keys = np.arange(n, dtype=np.uint64) * np.uint64(3) + np.uint64(5001)
    crop = root.require_group(f"crop_runs/{CROP}")
    authority = {"authority": "fixture", "height": frame_h, "width": frame_w}
    record = {
        "schema_id": "palette.roi_pixel_provider_record.v1",
        "schema_version": 1,
        "crop_run": CROP,
        "frame_shape_authority": authority,
        "frame_shape": [frame_h, frame_w],
    }
    crop.attrs.update(
        {
            "schema_id": HYBRID_CROP_RUN_SCHEMA_ID,
            "crop_storage_mode": "geometry_only",
            "source_pixels": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
            "roi_pixel_provider": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
            "roi_pixel_contract": orange_mono_pynvvc_luma_hybrid_pixel_contract(),
            "roi_size": [roi_h, roi_w],
            "source_media_profile": "rolling_clip_collection_v1",
            "source_media_members": members,
            "provider_record": record,
            "provider_record_sha256": canonical_json_sha256(record),
            "source_full_frame_shape_authority": authority,
            "crop_signature": "parallel-signature",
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
    if supplemental:
        manifest = _write_flat_cache(
            tmp_path,
            "parallel_supplemental",
            pixels=np.stack(supplemental),
            archive=archive,
            crop_group=crop,
            contract=orange_mono_pynvvc_luma_pixel_contract(source_pixels=SOURCE_PIXELS_RAW_CAMERA_VIDEO),
        )
        crop.attrs["supplemental_roi_cache_manifest"] = str(manifest)

    receipt_workers = []
    for m, (lo, hi) in enumerate(bounds):
        path = f"subject_mask_shard_runs/clip_{m:02d}"
        shard = root.require_group(path)
        shard.create_array("instance_key", data=keys[lo:hi])
        shard.create_array("source_crop_row_ids", data=np.arange(lo, hi, dtype=np.int64))
        recorded = m not in unrecorded_clips
        shard_pixels: dict[str, Any] = {
            "decoded_shape": [hi - lo, roi_h, roi_w],
            "pixel_contract": orange_mono_pynvvc_luma_hybrid_pixel_contract(),
        }
        if recorded:
            shard_pixels["decoded_pixels_sha256"] = _sha(pixels[lo:hi])
        identity = build_subject_mask_scientific_identity(
            stage_kind="raw_subject_mask",
            model={"role": "fixture"},
            crop={"run_id": CROP},
            pixels=shard_pixels,
            row_identity={"row_count": hi - lo},
            inference_contract={"segmenter": "fixture"},
            schema_version=1,
        )
        shard.attrs.update({"subject_mask_scientific_identity": identity, "source_crop_run": CROP})
        if recorded:
            shard.attrs["source_roi_pixels_sha256"] = _sha(pixels[lo:hi])
        receipt_workers.append(
            {
                "global_row_interval": {"start_row": lo, "stop_row": hi},
                "run_path": f"refined_subject_masks_runs/{REFINED}",
                "scientific_identity": _refined_identity(path, identity["digest"]),
            }
        )

    run_path = f"refined_subject_masks_runs/{REFINED}"
    refined = root.require_group(run_path)
    row_arrays = {
        "instance_key": keys,
        "source_crop_row_ids": np.arange(n, dtype=np.int64),
        "source_acquisition_frame_index": np.arange(n, dtype=np.int64),
    }
    for name, values in row_arrays.items():
        refined.create_array(name, data=values)
    xywh = np.column_stack([origins, np.tile([roi_w, roi_h], (n, 1))]).astype(np.float32)
    refined.create_array("source_crop_xywh", data=xywh)
    refined.create_array("masks_roi", data=masks, chunks=(256, 1, roi_h, roi_w))
    refined.attrs["mask_labels"] = list(LABELS)
    receipt_payload = {
        "semantic_coverage": {"unit_count": len(bounds)},
        "arrays": {},
        "producer_evidence": {"workers": receipt_workers},
    }
    receipt = {"payload": receipt_payload, "payload_digest": canonical_json_sha256(receipt_payload)}
    relative = f"{run_path}/source_validation_receipt.json"
    data = json.dumps(receipt).encode()
    (archive / relative).write_bytes(data)
    payload = {
        "run_id": REFINED,
        "arrays": {name: canonical_json_sha256(values.tolist()) for name, values in row_arrays.items()},
        "source": {
            "validation_receipt": {
                "schema_id": "palette.subject_mask.source_validation_receipt",
                "schema_version": 2,
                "payload_digest": receipt["payload_digest"],
                "relative_path": relative,
                "document_sha256": hashlib.sha256(data).hexdigest(),
                "storage": "strict_json_sidecar_v1",
                "semantic_unit_count": len(bounds),
                "array_count": 0,
            }
        },
    }
    refined.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = {
        "schema_id": SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
        "schema_version": 5,
        "payload": payload,
        "payload_digest": canonical_json_sha256(payload),
    }
    zarr.consolidate_metadata(str(archive))
    return Recording(archive, pixels, bounds, videos)


def _resolved(recording: Recording) -> producer.ResolvedEyeGeometrySource:
    root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    path = f"refined_subject_masks_runs/{REFINED}"
    store = open_mask_store(root[path], source_path=path, prefer="dense")
    return producer.ResolvedEyeGeometrySource(
        source_root=root,
        source_zarr_path=recording.path.resolve(),
        refined_run_name=REFINED,
        subject_mask_bundle_id=None,
        row_count=int(store.n_rows),
        roi_shape_hw=tuple(store.shape_hw),
        mask_encoding=store.encoding,
        eye_channel_indices=(store.component_index("eye_left"), store.component_index("eye_right")),
        source_camera_offsets_xy=np.asarray(root[path]["source_crop_xywh"][:, :2], dtype=np.float64),
        refined_binding=build_refined_source_binding(root, REFINED),
    )


def _produce(
    recording: Recording,
    tmp_path: Path,
    name: str,
    *,
    workers: int,
    factory: Any = SyntheticLumaFrameReader,
    **reader_options: Any,
) -> tuple[dict[str, Any], Any]:
    resolved = _resolved(recording)
    context = EyeGeometryPixelSourceContext(
        source_zarr_path=resolved.source_zarr_path,
        refined_run_name=REFINED,
        refined_run_path=resolved.refined_run_path,
        subject_mask_bundle_id=None,
        row_count=resolved.row_count,
        roi_shape_hw=resolved.roi_shape_hw,
    )
    provider = eye_geometry_pixel_reader_provider_factory(
        acquisition_crop_reader_factory=factory, max_block_rows=64, **reader_options
    )(context)
    output_root = zarr.open_group(str(tmp_path / name), mode="a", use_consolidated=False)
    try:
        summary = producer.write_eye_geometry_run(
            resolved,
            output_root=output_root,
            pixel_provider=provider,
            recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
            run_name=RUN_NAME,
            workers=workers,
            compute_rows=COMPUTE_ROWS,
            command="pytest eye geometry parallel apply",
        )
    finally:
        provider.close()
    return summary, output_root


def _arrays(output_root: Any) -> dict[str, np.ndarray]:
    run = output_root[eye_geometry_run_path(RUN_NAME)]
    out: dict[str, np.ndarray] = {}

    def walk(group: Any, prefix: str) -> None:
        for key, array in group.arrays():
            out[f"{prefix}{key}"] = np.asarray(array[...])
        for key, child in group.groups():
            walk(child, f"{prefix}{key}/")

    walk(run, "")
    return out


def _scientific(output_root: Any) -> tuple[Any, Any]:
    attrs = dict(output_root[eye_geometry_run_path(RUN_NAME)].attrs)
    return attrs["eye_geometry_scientific_identity"], attrs.get("eye_geometry_candidate_status")


def _assert_unsealed_failed(output_root: Any, source_root: Any) -> None:
    attrs = dict(output_root[eye_geometry_run_path(RUN_NAME)].attrs)
    assert attrs["palette_run_completion_status"] == "failed"
    assert "eye_geometry_scientific_identity" not in attrs
    assert "eye_geometry_run_manifest" not in attrs
    codes = {issue.code for issue in validate_eye_geometry_run(output_root, RUN_NAME, source_root=source_root)}
    assert "run_incomplete" in codes


# ---------------------------------------------------------------------------
# Equivalence
# ---------------------------------------------------------------------------


def test_any_worker_count_writes_identical_arrays_identity_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = build_clipped_recording(tmp_path)
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    log = tmp_path / "reads.log"
    monkeypatch.setenv(frames_mod.READ_LOG_ENV, str(log))
    reference = None
    for index, workers in enumerate((1, 2, 3, 6)):
        log.write_text("")
        summary, output_root = _produce(recording, tmp_path, f"out_{index}.zarr", workers=workers)
        assert validate_eye_geometry_run(output_root, RUN_NAME, source_root=source_root) == ()
        assert summary["candidate_status"] == "pixels_verified_candidate"
        assert summary["decode_backend"] == DECODE_BACKEND_INJECTED_FRAME_READER
        # Most rows measure (edge rows may fail honestly), so the comparison has content.
        assert min(summary["success_rows"].values()) > sum(CLIP_ROWS) // 2, summary["success_rows"]
        # The driver writes whole write blocks in row order in every mode.
        assert summary["write_blocks"] == [(0, 512), (512, 1024), (1024, 1300)]
        reads = [line.split() for line in log.read_text().splitlines()]
        assert reads, "no frame was read"
        if workers == 1:
            assert summary["pixel_read_mode"] == "serial" and summary["pixel_read_processes"] == 1
            assert {pid for pid, _video, _frame in reads} == {str(os.getpid())}
        else:
            assert summary["pixel_read_mode"] == "digest_scope_workers"
            assert summary["pixel_read_processes"] == min(workers, len(CLIP_ROWS))
            # The driver decodes nothing; each clip (= digest scope) is read,
            # in order, by exactly one worker process.
            assert str(os.getpid()) not in {pid for pid, _video, _frame in reads}
            readers_of: dict[str, set[str]] = {}
            frames_of: dict[str, list[int]] = {}
            for pid, video, frame in reads:
                readers_of.setdefault(video, set()).add(pid)
                frames_of.setdefault(video, []).append(int(frame))
            assert all(len(pids) == 1 for pids in readers_of.values()), readers_of
            assert len({pid for pids in readers_of.values() for pid in pids}) > 1
            assert all(frames == sorted(frames) for frames in frames_of.values())
        params = dict(output_root[eye_geometry_run_path(RUN_NAME)].attrs)["run_provenance"]["params"]
        assert params["workers"] == workers
        current = (_arrays(output_root), *_scientific(output_root))
        if reference is None:
            reference = current
            identity = current[1]
            assert [c["consumed_pixels_sha256"] for c in identity["pixel_source"]["comparisons"]] == [
                _sha(recording.pixels[lo:hi]) for lo, hi in recording.bounds
            ]
            assert identity["pixel_source"]["pixels_verified"] is True
            continue
        arrays, identity, status = current
        assert sorted(arrays) == sorted(reference[0])
        for name, values in reference[0].items():
            assert arrays[name].dtype == values.dtype and arrays[name].tobytes() == values.tobytes(), name
        assert identity == reference[1]
        assert status == reference[2]


def test_an_unverified_scope_gives_the_same_unverified_candidate_in_parallel(tmp_path: Path) -> None:
    recording = build_clipped_recording(tmp_path, unrecorded_clips=(1,))
    results = [_produce(recording, tmp_path, f"out_{w}.zarr", workers=w) for w in (1, 3)]
    for summary, _root in results:
        assert summary["candidate_status"] == "pixels_unverified_candidate"
        assert summary["pixels_verified"] is False
    (serial, serial_root), (parallel, parallel_root) = results
    assert parallel["pixel_read_mode"] == "digest_scope_workers"
    assert _scientific(serial_root) == _scientific(parallel_root)
    comparisons = _scientific(parallel_root)[0]["pixel_source"]["comparisons"]
    assert [c["mask_run_recorded_pixels_sha256"] is None for c in comparisons] == [False, True, False, False, False]


def test_flat_roi_cache_rows_in_parallel_scopes_match_serial(tmp_path: Path) -> None:
    recording = build_clipped_recording(tmp_path)
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    cache = _write_flat_cache(
        tmp_path,
        "parallel_main",
        pixels=recording.pixels,
        archive=recording.path.resolve(),
        crop_group=source_root[f"crop_runs/{CROP}"],
        contract=orange_mono_pynvvc_luma_hybrid_pixel_contract(),
    )
    outputs = []
    for workers in (1, 3):
        summary, root = _produce(recording, tmp_path, f"cache_{workers}.zarr", workers=workers, flat_roi_cache_manifests=[cache])
        assert summary["decode_backend"] == DECODE_BACKEND_FLAT_ROI_CACHE
        assert summary["candidate_status"] == "pixels_verified_candidate"
        outputs.append((_arrays(root), *_scientific(root)))
    assert outputs[1][1:] == outputs[0][1:]
    for name, values in outputs[0][0].items():
        assert outputs[1][0][name].tobytes() == values.tobytes(), name


def test_single_scope_recording_keeps_decode_serial_and_matches(tmp_path: Path) -> None:
    recording = build_clipped_recording(tmp_path, clip_rows=(600,), supplemental_rows=(17,))
    serial, serial_root = _produce(recording, tmp_path, "one_1.zarr", workers=1)
    parallel, parallel_root = _produce(recording, tmp_path, "one_2.zarr", workers=2)
    assert parallel["pixel_read_mode"] == "driver_reads_workers_measure"
    assert parallel["pixel_read_processes"] == 1
    assert _scientific(serial_root) == _scientific(parallel_root)
    for name, values in _arrays(serial_root).items():
        assert _arrays(parallel_root)[name].tobytes() == values.tobytes(), name


# ---------------------------------------------------------------------------
# Failure semantics in the parallel path
# ---------------------------------------------------------------------------


def _tamper_keeping_stat(path: Path) -> None:
    """Change one stored pixel; keep size and mtime (as a decoder difference would look)."""

    stat = path.stat()
    frames = np.load(path, allow_pickle=False)
    frames[:, 5, 5] ^= 0x10
    write_synthetic_video(path, frames)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size


@pytest.mark.parametrize("workers", [1, 3])
def test_a_mismatching_scope_aborts_and_leaves_the_run_unsealed(tmp_path: Path, workers: int) -> None:
    recording = build_clipped_recording(tmp_path)
    _tamper_keeping_stat(recording.videos[3])
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    with pytest.raises(EyeGeometryPixelDigestMismatchError, match=r"Rows \[702, 1013\)"):
        _produce(recording, tmp_path, "mismatch.zarr", workers=workers)
    output_root = zarr.open_group(str(tmp_path / "mismatch.zarr"), mode="r", use_consolidated=False)
    _assert_unsealed_failed(output_root, source_root)


@pytest.mark.parametrize(
    ("mode", "error", "match"),
    [
        ("exit", producer.EyeGeometryProducerError, "worker process died"),
        ("raise", RuntimeError, "injected worker read failure"),
    ],
)
def test_a_failing_worker_aborts_and_leaves_the_run_unsealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, error: type, match: str
) -> None:
    recording = build_clipped_recording(tmp_path)
    monkeypatch.setenv(frames_mod.DRIVER_PID_ENV, str(os.getpid()))
    monkeypatch.setenv(frames_mod.CRASH_VIDEO_ENV, recording.videos[2].name)
    monkeypatch.setenv(frames_mod.CRASH_FRAME_ENV, "0")
    monkeypatch.setenv(frames_mod.CRASH_MODE_ENV, mode)
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    with pytest.raises(error, match=match):
        _produce(recording, tmp_path, "crash.zarr", workers=3, factory=CrashingLumaFrameReader)
    output_root = zarr.open_group(str(tmp_path / "crash.zarr"), mode="r", use_consolidated=False)
    _assert_unsealed_failed(output_root, source_root)


# ---------------------------------------------------------------------------
# plan: read-only, no decoder, reports scopes and parallelism
# ---------------------------------------------------------------------------


def _plan(recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int) -> dict[str, Any]:
    resolved = _resolved(recording)
    monkeypatch.setattr(
        producer,
        "resolve_eye_geometry_producer_source",
        lambda source_root, **_kwargs: producer.ResolvedEyeGeometrySource(
            **{**resolved.__dict__, "source_root": source_root}
        ),
    )
    return producer.plan_eye_geometry_run(
        recording.path,
        run_name=RUN_NAME,
        recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
        subject_mask_bundle_id="bundle",
        output_zarr_path=tmp_path / "never.zarr",
        workers=workers,
    )


def test_plan_reports_scopes_and_parallelism_with_the_default_reader_and_no_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = build_clipped_recording(tmp_path)
    before = sorted((p.relative_to(recording.path), p.stat().st_mtime_ns) for p in recording.path.rglob("*"))
    plan = _plan(recording, tmp_path, monkeypatch, workers=8)
    # Default reader (CropImageSource's PyNvVC reader): resolved, never constructed.
    assert plan["pixel_provider"] == "verified_pixel_reader"
    assert plan["pixel_source"]["decode_backend"] == DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA
    assert plan["pixel_source"]["digest_scope_count"] == len(CLIP_ROWS)
    assert plan["pixel_source"]["largest_digest_scope_rows"] == max(CLIP_ROWS)
    assert plan["parallelism"]["pixel_read_mode"] == "digest_scope_workers"
    assert plan["parallelism"]["effective_pixel_read_processes"] == len(CLIP_ROWS)
    assert not (tmp_path / "never.zarr").exists()
    after = sorted((p.relative_to(recording.path), p.stat().st_mtime_ns) for p in recording.path.rglob("*"))
    assert after == before

    single = build_clipped_recording(tmp_path / "single", clip_rows=(40,), supplemental_rows=(5,))
    plan = _plan(single, tmp_path, monkeypatch, workers=8)
    assert plan["pixel_source"]["digest_scope_count"] == 1
    assert plan["parallelism"]["pixel_read_mode"] == "driver_reads_workers_measure"
    assert plan["parallelism"]["effective_pixel_read_processes"] == 1
    assert "never split" in plan["parallelism"]["note"]
    assert _plan(single, tmp_path, monkeypatch, workers=1)["parallelism"]["pixel_read_mode"] == "serial"


# ---------------------------------------------------------------------------
# The production decode (GPU; not part of the non-GPU suite)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_real_pynvvc_reader_reproduces_every_clip_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lossless clip videos decoded by CropImageSource's real PyNvVC reader, serial and per scope."""

    from tests.unit.fisheye.test_crop_pynvvc_decode import _write_lossless_video

    monkeypatch.undo()  # restore the real PynvvcLumaRgbReader (and the git identity seam below)
    monkeypatch.setattr(
        producer, "git_identity", lambda: {"git_sha": COMMIT, "git_short_sha": "dddddddd", "git_dirty": False}
    )
    monkeypatch.setattr(contract, "EYE_GEOMETRY_ROWS_PER_SHARD", WRITE_ROWS)

    def lossless(path: Path, frames: np.ndarray) -> Path:
        directory = path.parent / path.name.replace(".", "_")
        directory.mkdir()
        return _write_lossless_video(directory, list(frames), "pc")

    try:
        from fisheye.shared.pynvvc_luma_rgb import PynvvcLumaRgbReader  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PyNvVideoCodec reader is unavailable: {exc}")
    recording = build_clipped_recording(
        tmp_path, clip_rows=(30, 25, 20), roi=(64, 96), frame=(160, 240), supplemental_rows=(31,), video_writer=lossless
    )
    for workers in (1, 2):
        summary, _root = _produce(recording, tmp_path, f"gpu_{workers}.zarr", workers=workers, factory=None)
        assert summary["decode_backend"] == DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA
        assert summary["candidate_status"] == "pixels_verified_candidate"
