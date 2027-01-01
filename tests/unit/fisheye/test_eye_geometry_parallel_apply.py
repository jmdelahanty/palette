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
import subprocess
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_geometry_runs as producer
import fisheye.shared.crop_image_source as crop_mod
import fisheye.shared.eye_geometry_run_contract as contract
from fisheye.shared.gpu_compute_mode import probe_gpu_compute_mode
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
from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID,
    raster_index_points_to_pixel_edge,
)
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
        producer, "git_identity", lambda **_kwargs: {"git_sha": COMMIT, "git_short_sha": "dddddddd", "git_dirty": False}
    )
    monkeypatch.setattr(contract, "EYE_GEOMETRY_ROWS_PER_SHARD", WRITE_ROWS)

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("A PyNvVC decoder was constructed in a non-GPU test.")

    monkeypatch.setattr(crop_mod, "PynvvcLumaRgbReader", refuse)
    # Hermetic default GPU compute-mode probe (never runs nvidia-smi here).
    monkeypatch.setattr(
        producer,
        "probe_gpu_compute_mode",
        lambda: {"status": "unknown", "method": "test_default", "unknown_reason": "hermetic test default"},
    )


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
    padding_value: int = 0,
) -> Recording:
    """Write the clipped recording.  ``video_writer(path, frames) -> path`` writes one clip video.

    ``padding_value`` fills the out-of-frame (geometric) padding of edge rows,
    as a lossy decode of recorder-written zeros would; the recorded digests
    are of these pixels, so verification is unaffected.
    """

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
        pixels[row][~in_frame[row]] = np.uint8(padding_value)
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
    gpu_compute_mode_probe: Any = None,
    recipe_id: str = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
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
            # The test builds the verified pixel reader itself, as apply does.
            pixel_provider_record=contract.build_pixel_provider_record("verified_pixel_reader"),
            recipe_id=recipe_id,
            run_name=RUN_NAME,
            workers=workers,
            compute_rows=COMPUTE_ROWS,
            command="pytest eye geometry parallel apply",
            gpu_compute_mode_probe=gpu_compute_mode_probe,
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
        if workers == 1:
            monkeypatch.delenv(frames_mod.RENDEZVOUS_DIR_ENV, raising=False)
        else:
            # A scope's reader waits until a second worker process has opened
            # one, so "more than one process read" below does not depend on
            # how quickly the runner starts its workers.
            rendezvous = tmp_path / f"rendezvous_{index}"
            rendezvous.mkdir()
            monkeypatch.setenv(frames_mod.RENDEZVOUS_DIR_ENV, str(rendezvous))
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
            assert identity["pixel_provider"] == {"kind": "verified_pixel_reader", "factory": None}
            continue
        arrays, identity, status = current
        assert sorted(arrays) == sorted(reference[0])
        for name, values in reference[0].items():
            assert arrays[name].dtype == values.dtype and arrays[name].tobytes() == values.tobytes(), name
        assert identity == reference[1]
        assert status == reference[2]


def custom_reader_provider_factory(context: EyeGeometryPixelSourceContext) -> Any:
    """A custom factory (``--pixel-provider`` style) that happens to return the
    verified reader: the run records what apply was handed, not what the
    provider is."""

    return eye_geometry_pixel_reader_provider_factory(
        acquisition_crop_reader_factory=SyntheticLumaFrameReader, max_block_rows=64
    )(context)


CUSTOM_FACTORY_SPEC = f"{__name__}:custom_reader_provider_factory"


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (None, {"kind": "verified_pixel_reader", "factory": None}),
        (CUSTOM_FACTORY_SPEC, {"kind": "custom", "factory": CUSTOM_FACTORY_SPEC}),
        (custom_reader_provider_factory, {"kind": "custom", "factory": "python_callable_not_named"}),
    ],
    ids=["verified_reader", "module_factory_string", "python_callable"],
)
def test_serial_and_scope_parallel_apply_record_the_same_provider_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factory: Any, expected: dict[str, Any]
) -> None:
    recording = build_clipped_recording(tmp_path)
    _patch_resolution(recording, monkeypatch)
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    outputs = []
    for workers in (1, 3):
        output = tmp_path / f"apply_{workers}.zarr"
        summary = producer.apply_eye_geometry_run(
            recording.path,
            run_name=RUN_NAME,
            recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
            subject_mask_bundle_id="bundle",
            output_zarr_path=output,
            workers=workers,
            compute_rows=COMPUTE_ROWS,
            command="pytest provider identity",
            **(
                {"pixel_provider_factory": factory}
                if factory is not None
                else {
                    "pixel_reader_options": producer.default_pixel_reader_options(
                        acquisition_crop_reader_factory=SyntheticLumaFrameReader, max_block_rows=64
                    )
                }
            ),
        )
        assert summary["pixel_read_mode"] == ("serial" if workers == 1 else "digest_scope_workers")
        assert summary["pixel_provider_record"] == expected
        root = zarr.open_group(str(output), mode="r", use_consolidated=False)
        assert validate_eye_geometry_run(root, RUN_NAME, source_root=source_root) == ()
        identity, status = _scientific(root)
        assert identity["pixel_provider"] == expected
        authority = contract.build_eye_geometry_run_authority(root, RUN_NAME, source_root=source_root)
        assert authority["pixel_provider"] == expected
        outputs.append((_arrays(root), identity, status))
    (serial_arrays, serial_identity, serial_status), (arrays, identity, status) = outputs
    assert identity == serial_identity and status == serial_status
    for name, values in serial_arrays.items():
        assert arrays[name].tobytes() == values.tobytes(), name


def test_a_verified_reader_record_needs_the_verified_reader_provider(tmp_path: Path) -> None:
    """write_eye_geometry_run refuses a verified_pixel_reader record for any
    other provider, and a record outside the closed forms."""

    recording = build_clipped_recording(tmp_path)
    resolved = _resolved(recording)
    output_root = zarr.open_group(str(tmp_path / "never.zarr"), mode="a", use_consolidated=False)

    class NotTheReader:
        def comparison_row_ranges(self):
            return ((0, resolved.row_count),)

        def read_rows(self, start, stop):
            raise AssertionError("never read")

        def pixel_binding_inputs(self):
            raise AssertionError("never bound")

    for record, match in (
        ({"kind": "verified_pixel_reader", "factory": None}, "needs the verified pixel reader provider"),
        ({"kind": "standard", "factory": None}, "pixel_provider_record refused"),
        ({"kind": "custom", "factory": None}, "pixel_provider_record refused"),
        ({"kind": "custom", "factory": "m:f", "extra": 1}, "pixel_provider_record must be exactly"),
    ):
        with pytest.raises(producer.EyeGeometryProducerError, match=match):
            producer.write_eye_geometry_run(
                resolved,
                output_root=output_root,
                pixel_provider=NotTheReader(),
                pixel_provider_record=record,
                recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
                run_name=RUN_NAME,
            )
    assert "analysis" not in zarr.open_group(str(tmp_path / "never.zarr"), mode="r", use_consolidated=False)


def test_a_verified_reader_record_needs_exactly_the_verified_reader_types(tmp_path: Path) -> None:
    """A provider subclass, and the real provider class around a duck-typed
    reader, are refused for a verified_pixel_reader record before any output."""

    from fisheye.shared.eye_geometry_pixel_source import (
        EyeGeometryPixelReader,
        EyeGeometryPixelReaderProvider,
    )

    recording = build_clipped_recording(tmp_path)
    resolved = _resolved(recording)
    context = EyeGeometryPixelSourceContext(
        source_zarr_path=resolved.source_zarr_path,
        refined_run_name=REFINED,
        refined_run_path=resolved.refined_run_path,
        subject_mask_bundle_id=None,
        row_count=resolved.row_count,
        roi_shape_hw=resolved.roi_shape_hw,
    )
    real = eye_geometry_pixel_reader_provider_factory(
        acquisition_crop_reader_factory=SyntheticLumaFrameReader, max_block_rows=64
    )(context)
    assert type(real) is EyeGeometryPixelReaderProvider and type(real.reader) is EyeGeometryPixelReader

    class SubclassedProvider(EyeGeometryPixelReaderProvider):
        pass

    class DuckReader:
        """Delegates to the real reader: it would serve the same pixels."""

        def __init__(self, reader: Any) -> None:
            self._reader = reader

        def __getattr__(self, name: str) -> Any:
            return getattr(self._reader, name)

    output_path = tmp_path / "never.zarr"
    output_root = zarr.open_group(str(output_path), mode="a", use_consolidated=False)
    try:
        subclassed = SubclassedProvider(
            real.reader, row_count=resolved.row_count, roi_shape_hw=resolved.roi_shape_hw
        )
        wrapped_duck = EyeGeometryPixelReaderProvider(
            DuckReader(real.reader), row_count=resolved.row_count, roi_shape_hw=resolved.roi_shape_hw
        )
        for provider in (subclassed, wrapped_duck):
            with pytest.raises(
                producer.EyeGeometryProducerError,
                match=r"needs the verified pixel reader provider \(exactly EyeGeometryPixelReaderProvider "
                r"over an EyeGeometryPixelReader\)",
            ):
                producer.write_eye_geometry_run(
                    resolved,
                    output_root=output_root,
                    pixel_provider=provider,
                    pixel_provider_record=contract.build_pixel_provider_record("verified_pixel_reader"),
                    recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
                    run_name=RUN_NAME,
                )
    finally:
        real.close()
    assert "analysis" not in zarr.open_group(str(output_path), mode="r", use_consolidated=False)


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
# Recipe v2 (pixel-edge centres) in every parallel mode
# ---------------------------------------------------------------------------


def _assert_v2_is_v1_with_pixel_edge_centres(
    v1_arrays: dict[str, np.ndarray], v1_identity: dict[str, Any], v2_arrays: dict[str, np.ndarray], v2_identity: dict[str, Any]
) -> None:
    """Every array equal except the ellipse centres, which are exactly v1's on
    the pixel-edge ruler; the identities differ only in the recipe."""

    assert sorted(v2_arrays) == sorted(v1_arrays)
    params = {f"components/{component}/ellipse_params" for component in contract.EYE_GEOMETRY_COMPONENT_ORDER}
    assert params <= set(v1_arrays)
    for name, values in v1_arrays.items():
        if name not in params:
            assert v2_arrays[name].dtype == values.dtype and v2_arrays[name].tobytes() == values.tobytes(), name
            continue
        left, right = values, v2_arrays[name]
        assert right.dtype == left.dtype and right.shape == left.shape, name
        assert right[:, 2:].tobytes() == left[:, 2:].tobytes(), name
        finite = np.isfinite(left[:, 0])
        assert finite.sum() > left.shape[0] // 2, name
        assert np.array_equal(finite, np.isfinite(right[:, 0])), name
        # Workers measuring with v1 would leave these equal to v1's centres.
        assert not np.array_equal(right[finite, :2], left[finite, :2]), name
        np.testing.assert_array_equal(right[finite, :2], raster_index_points_to_pixel_edge(left[finite, :2]))
    assert v1_identity["recipe"]["recipe_id"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID
    assert v1_identity["recipe"]["recipe_sha256"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.digest
    assert v2_identity["recipe"]["recipe_id"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID
    assert v2_identity["recipe"]["recipe_sha256"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.digest
    assert {k: v for k, v in v2_identity.items() if k != "recipe"} == {
        k: v for k, v in v1_identity.items() if k != "recipe"
    }


@pytest.mark.parametrize(
    ("clip_rows", "supplemental_rows", "workers", "mode"),
    [
        (CLIP_ROWS, (390, 1100), 3, "digest_scope_workers"),
        ((600,), (17,), 2, "driver_reads_workers_measure"),
    ],
    ids=["digest_scope_workers", "driver_reads_workers_measure"],
)
def test_v2_parallel_run_is_the_serial_v2_run_and_v1_with_pixel_edge_centres(
    tmp_path: Path, clip_rows: tuple[int, ...], supplemental_rows: tuple[int, ...], workers: int, mode: str
) -> None:
    """Workers must measure with the run's recipe: a v2 run in a parallel mode
    is byte-identical to the serial v2 run, and its centres are the v1 run's
    on the pixel-edge ruler (a worker measuring v1 would store raster centres
    under the v2 label)."""

    recording = build_clipped_recording(tmp_path, clip_rows=clip_rows, supplemental_rows=supplemental_rows)
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    runs: dict[str, tuple[dict[str, np.ndarray], Any, Any]] = {}
    for label, recipe_id, run_workers in (
        ("v1_serial", DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID, 1),
        ("v2_serial", DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID, 1),
        ("v2_parallel", DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID, workers),
    ):
        summary, root = _produce(recording, tmp_path, f"{label}.zarr", workers=run_workers, recipe_id=recipe_id)
        assert summary["pixel_read_mode"] == ("serial" if run_workers == 1 else mode), label
        assert summary["candidate_status"] == "pixels_verified_candidate", label
        assert validate_eye_geometry_run(root, RUN_NAME, source_root=source_root) == (), label
        runs[label] = (_arrays(root), *_scientific(root))

    serial_arrays, serial_identity, serial_status = runs["v2_serial"]
    arrays, identity, status = runs["v2_parallel"]
    assert sorted(arrays) == sorted(serial_arrays)
    for name, values in serial_arrays.items():
        assert arrays[name].dtype == values.dtype and arrays[name].tobytes() == values.tobytes(), name
    assert identity == serial_identity and status == serial_status
    v1_arrays, v1_identity, v1_status = runs["v1_serial"]
    assert status == v1_status
    _assert_v2_is_v1_with_pixel_edge_centres(v1_arrays, v1_identity, arrays, identity)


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


def _patch_resolution(recording: Recording, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolved(recording)
    monkeypatch.setattr(
        producer,
        "resolve_eye_geometry_producer_source",
        lambda source_root, **_kwargs: producer.ResolvedEyeGeometrySource(
            **{**resolved.__dict__, "source_root": source_root}
        ),
    )


def _plan(
    recording: Recording,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    gpu_compute_mode_probe: Any = None,
) -> dict[str, Any]:
    _patch_resolution(recording, monkeypatch)
    return producer.plan_eye_geometry_run(
        recording.path,
        run_name=RUN_NAME,
        recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
        subject_mask_bundle_id="bundle",
        output_zarr_path=tmp_path / "never.zarr",
        workers=workers,
        gpu_compute_mode_probe=gpu_compute_mode_probe,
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
# Shared-mode GPU pre-flight for per-scope decoders
# ---------------------------------------------------------------------------


def _device(mode: str, status: str) -> dict[str, Any]:
    return {"index": "0", "uuid": "GPU-test-0", "compute_mode": mode, "status": status}


EXCLUSIVE = {
    "status": "not_shared",
    "method": "injected",
    "unknown_reason": None,
    "devices": [_device("Exclusive_Process", "not_shared")],
    "not_shared_devices": [_device("Exclusive_Process", "not_shared")],
}
SHARED = {
    "status": "shared",
    "method": "injected",
    "unknown_reason": None,
    "devices": [_device("Default", "shared")],
    "not_shared_devices": [],
}


class _Probe:
    """Injected compute-mode probe: returns ``result`` or raises it; counts calls."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls = 0

    def __call__(self) -> dict[str, Any]:
        self.calls += 1
        if isinstance(self.result, BaseException):
            raise self.result
        return dict(self.result)


@pytest.fixture
def injected_reader_is_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat the synthetic injected reader as a GPU decoder (as PyNvVC is) for the pre-flight."""

    monkeypatch.setattr(
        producer,
        "GPU_DECODER_BACKENDS",
        frozenset({DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA, DECODE_BACKEND_INJECTED_FRAME_READER}),
    )


def _assert_remedies(message: str) -> None:
    assert 'mode=shared:j_exclusive=yes' in message, message
    assert "--workers 1" in message, message
    assert "shared (Default) compute mode" in message, message


def test_apply_refuses_scope_workers_on_an_exclusive_gpu_before_creating_any_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production route: default reader (PyNvVC, never constructed), five clips, three workers."""

    recording = build_clipped_recording(tmp_path)
    _patch_resolution(recording, monkeypatch)
    probe = _Probe(EXCLUSIVE)
    output = tmp_path / "refused.zarr"
    with pytest.raises(producer.EyeGeometryProducerError) as info:
        producer.apply_eye_geometry_run(
            recording.path,
            run_name=RUN_NAME,
            recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
            subject_mask_bundle_id="bundle",
            output_zarr_path=output,
            workers=3,
            gpu_compute_mode_probe=probe,
        )
    message = str(info.value)
    assert message.startswith("Refusing parallel apply before writing anything")
    assert "GPU 0 (GPU-test-0) is in Exclusive_Process mode" in message
    assert "CUDA_ERROR_DEVICE_UNAVAILABLE" in message
    _assert_remedies(message)
    assert not output.exists()  # no store, so no unsealed run left behind
    assert probe.calls == 1  # plan and pre-flight share one observation


def test_plan_reports_the_gpu_shared_mode_decision_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = build_clipped_recording(tmp_path)
    probe = _Probe(EXCLUSIVE)
    gate = _plan(recording, tmp_path, monkeypatch, workers=3, gpu_compute_mode_probe=probe)["parallelism"][
        "gpu_shared_mode"
    ]
    assert gate["required"] is True and gate["decision"] == "refuse"
    assert gate["decode_backend"] == DECODE_BACKEND_PYNVVC_SEQUENTIAL_LUMA
    assert gate["observation"]["devices"][0]["compute_mode"] == "Exclusive_Process"
    _assert_remedies(gate["message"])
    assert not (tmp_path / "never.zarr").exists()

    one_worker = _Probe(EXCLUSIVE)
    gate = _plan(recording, tmp_path, monkeypatch, workers=1, gpu_compute_mode_probe=one_worker)["parallelism"][
        "gpu_shared_mode"
    ]
    assert (gate["required"], gate["decision"], gate["observation"]) == (False, "not_required", None)
    assert one_worker.calls == 0

    single = build_clipped_recording(tmp_path / "single", clip_rows=(40,), supplemental_rows=(5,))
    gate = _plan(single, tmp_path, monkeypatch, workers=8, gpu_compute_mode_probe=one_worker)["parallelism"][
        "gpu_shared_mode"
    ]
    assert gate["decision"] == "not_required" and one_worker.calls == 0


def test_scope_workers_refuse_in_the_writer_too_and_create_no_run_group(
    tmp_path: Path, injected_reader_is_gpu: None
) -> None:
    recording = build_clipped_recording(tmp_path)
    with pytest.raises(producer.EyeGeometryProducerError, match="Exclusive_Process") as info:
        _produce(recording, tmp_path, "refused.zarr", workers=3, gpu_compute_mode_probe=_Probe(EXCLUSIVE))
    _assert_remedies(str(info.value))
    output_root = zarr.open_group(str(tmp_path / "refused.zarr"), mode="r", use_consolidated=False)
    assert output_root.get(eye_geometry_run_path(RUN_NAME)) is None


def test_one_worker_or_one_scope_is_never_refused_on_an_exclusive_gpu(
    tmp_path: Path, injected_reader_is_gpu: None
) -> None:
    recording = build_clipped_recording(tmp_path)
    probe = _Probe(EXCLUSIVE)
    summary, _root = _produce(recording, tmp_path, "serial.zarr", workers=1, gpu_compute_mode_probe=probe)
    assert summary["pixel_read_mode"] == "serial"
    assert summary["parallelism"]["gpu_shared_mode"]["decision"] == "not_required"

    single = build_clipped_recording(tmp_path / "single", clip_rows=(300,), supplemental_rows=(5,))
    summary, _root = _produce(single, tmp_path, "one_scope.zarr", workers=2, gpu_compute_mode_probe=probe)
    assert summary["pixel_read_mode"] == "driver_reads_workers_measure"
    assert summary["parallelism"]["gpu_shared_mode"]["decision"] == "not_required"
    assert probe.calls == 0


def test_flat_roi_cache_scope_workers_open_no_gpu_decoder_and_are_not_refused(tmp_path: Path) -> None:
    recording = build_clipped_recording(tmp_path)
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    cache = _write_flat_cache(
        tmp_path,
        "gate_cache",
        pixels=recording.pixels,
        archive=recording.path.resolve(),
        crop_group=source_root[f"crop_runs/{CROP}"],
        contract=orange_mono_pynvvc_luma_hybrid_pixel_contract(),
    )
    probe = _Probe(EXCLUSIVE)
    summary, _root = _produce(
        recording, tmp_path, "cache.zarr", workers=3, gpu_compute_mode_probe=probe, flat_roi_cache_manifests=[cache]
    )
    assert summary["pixel_read_mode"] == "digest_scope_workers"
    gate = summary["parallelism"]["gpu_shared_mode"]
    assert gate["decision"] == "not_required" and gate["decode_backend"] == DECODE_BACKEND_FLAT_ROI_CACHE
    assert probe.calls == 0


def test_unknown_or_shared_mode_proceeds_records_the_observation_and_changes_no_identity(
    tmp_path: Path, injected_reader_is_gpu: None
) -> None:
    recording = build_clipped_recording(tmp_path)
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    _serial, serial_root = _produce(recording, tmp_path, "serial.zarr", workers=1)
    unavailable = _Probe(FileNotFoundError("nvidia-smi"))
    summary, unknown_root = _produce(recording, tmp_path, "unknown.zarr", workers=3, gpu_compute_mode_probe=unavailable)
    assert summary["pixel_read_mode"] == "digest_scope_workers" and unavailable.calls == 1
    gate = summary["parallelism"]["gpu_shared_mode"]
    assert (gate["required"], gate["decision"]) == (True, "proceed")
    assert gate["observation"]["status"] == "unknown"
    assert "FileNotFoundError" in gate["observation"]["unknown_reason"]
    assert validate_eye_geometry_run(unknown_root, RUN_NAME, source_root=source_root) == ()

    summary, shared_root = _produce(recording, tmp_path, "shared.zarr", workers=3, gpu_compute_mode_probe=_Probe(SHARED))
    gate = summary["parallelism"]["gpu_shared_mode"]
    assert gate["decision"] == "proceed" and gate["observation"]["devices"][0]["compute_mode"] == "Default"

    # Report only: same arrays, identity and candidate status as serial; nothing stored.
    for root in (unknown_root, shared_root):
        assert _scientific(root) == _scientific(serial_root)
        for name, values in _arrays(serial_root).items():
            assert _arrays(root)[name].tobytes() == values.tobytes(), name
        stored = json.dumps(dict(root[eye_geometry_run_path(RUN_NAME)].attrs), default=str)
        assert "gpu_shared_mode" not in stored and "compute_mode" not in stored


def test_a_cuda_device_unavailable_worker_failure_names_the_cause_and_remedies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = build_clipped_recording(tmp_path)
    monkeypatch.setenv(frames_mod.DRIVER_PID_ENV, str(os.getpid()))
    monkeypatch.setenv(frames_mod.CRASH_VIDEO_ENV, recording.videos[2].name)
    monkeypatch.setenv(frames_mod.CRASH_FRAME_ENV, "0")
    monkeypatch.setenv(frames_mod.CRASH_MODE_ENV, "cuda_unavailable")
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    with pytest.raises(producer.EyeGeometryProducerError) as info:
        _produce(recording, tmp_path, "cuda.zarr", workers=3, factory=CrashingLumaFrameReader)
    message = str(info.value)
    assert "could not use the GPU while reading digest scope 2" in message
    assert "CUDA_ERROR_DEVICE_UNAVAILABLE" in message
    assert "not in the Default (shared) compute mode" in message
    _assert_remedies(message)
    assert isinstance(info.value.__cause__, RuntimeError)  # the worker's error, chained
    output_root = zarr.open_group(str(tmp_path / "cuda.zarr"), mode="r", use_consolidated=False)
    _assert_unsealed_failed(output_root, source_root)


def test_a_dead_gpu_worker_names_the_shared_mode_cause_and_remedies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected_reader_is_gpu: None
) -> None:
    recording = build_clipped_recording(tmp_path)
    monkeypatch.setenv(frames_mod.DRIVER_PID_ENV, str(os.getpid()))
    monkeypatch.setenv(frames_mod.CRASH_VIDEO_ENV, recording.videos[2].name)
    monkeypatch.setenv(frames_mod.CRASH_FRAME_ENV, "0")
    monkeypatch.setenv(frames_mod.CRASH_MODE_ENV, "exit")
    with pytest.raises(producer.EyeGeometryProducerError, match="worker process died") as info:
        _produce(recording, tmp_path, "dead.zarr", workers=3, factory=CrashingLumaFrameReader)
    assert "Likely cause: the GPU is not in the Default (shared) compute mode" in str(info.value)
    _assert_remedies(str(info.value))
    assert info.value.__cause__ is not None


# ---------------------------------------------------------------------------
# The compute-mode probe (nvidia-smi through an injected runner)
# ---------------------------------------------------------------------------


class _Done:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _runner(result: Any, seen: list[list[str]] | None = None) -> Any:
    def run(command: list[str], **kwargs: Any) -> Any:
        assert kwargs["timeout"] > 0
        if seen is not None:
            seen.append(list(command))
        if isinstance(result, BaseException):
            raise result
        return result

    return run


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (FileNotFoundError("nvidia-smi"), "not found"),
        (subprocess.TimeoutExpired("nvidia-smi", 10), "did not answer"),
        (_Done(18, "Failed to initialize NVML: Driver/library version mismatch\n"), "version mismatch"),
        (_Done(0, ""), "listed no GPU"),
        (_Done(0, "0, GPU-a, [N/A]\n"), "reported no compute mode"),
    ],
)
def test_probe_is_unknown_when_nvidia_smi_cannot_tell(result: Any, reason: str) -> None:
    record = probe_gpu_compute_mode(environ={}, run=_runner(result))
    assert record["status"] == "unknown"
    assert reason in record["unknown_reason"]
    assert record["method"] == "nvidia-smi"


def test_probe_names_non_shared_devices_and_respects_cuda_visible_devices() -> None:
    seen: list[list[str]] = []
    output = _Done(0, "0, GPU-a, Default\n1, GPU-b, Exclusive_Process\n")
    record = probe_gpu_compute_mode(environ={}, run=_runner(output, seen))
    assert record["status"] == "not_shared"
    assert [d["uuid"] for d in record["not_shared_devices"]] == ["GPU-b"]
    assert record["device_scope"].startswith("all_host_gpus")
    assert "-i" not in seen[-1]

    record = probe_gpu_compute_mode(
        environ={"CUDA_VISIBLE_DEVICES": "GPU-a"}, run=_runner(_Done(0, "0, GPU-a, Default\n"), seen)
    )
    assert record["status"] == "shared" and record["device_scope"] == "cuda_visible_devices"
    assert seen[-1][-2:] == ["-i", "GPU-a"]

    calls: list[list[str]] = []
    record = probe_gpu_compute_mode(environ={"CUDA_VISIBLE_DEVICES": "-1"}, run=_runner(_Done(0), calls))
    assert record["status"] == "unknown" and "no GPU visible" in record["unknown_reason"] and calls == []


# ---------------------------------------------------------------------------
# The production decode (GPU; not part of the non-GPU suite)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_real_pynvvc_reader_reproduces_every_clip_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lossless clip videos decoded by CropImageSource's real PyNvVC reader, serial and per scope."""

    from tests.unit.fisheye.test_crop_pynvvc_decode import _write_lossless_video

    monkeypatch.undo()  # restore the real PynvvcLumaRgbReader (and the git identity seam below)
    monkeypatch.setattr(
        producer, "git_identity", lambda **_kwargs: {"git_sha": COMMIT, "git_short_sha": "dddddddd", "git_dirty": False}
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


# ---------------------------------------------------------------------------
# Non-zero decoded padding: counted, reported and stored, never refused
# ---------------------------------------------------------------------------


def _padding_expectation(recording: Recording, padding_value: int) -> dict[str, Any]:
    source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
    crop = source_root[f"crop_runs/{CROP}"]
    origins = np.asarray(crop["roi_coordinates_full"][:])
    roi_h, roi_w = (int(v) for v in crop.attrs["roi_size"])
    frame_h, frame_w = crop.attrs["provider_record"]["frame_shape"]
    in_frame = roi_in_frame_mask(origins, (roi_h, roi_w), (frame_h, frame_w))
    edge_rows = int(np.count_nonzero(~in_frame.all(axis=(1, 2))))
    assert edge_rows > 0
    return {
        "in_frame_derivation": (
            "geometry_roi_top_left_and_roi_shape_against_camera_frame_shape_not_pixel_values"
        ),
        "rows_with_out_of_frame_padding": edge_rows,
        "padding_nonzero_rows": edge_rows if padding_value else 0,
        "rows_counted": int(origins.shape[0]),
    }


@pytest.mark.parametrize("padding_value", [0, 9])
def test_padding_count_reaches_the_report_and_the_stored_run_in_every_read_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, padding_value: int
) -> None:
    clipped = build_clipped_recording(tmp_path / "clipped", padding_value=padding_value)
    single = build_clipped_recording(
        tmp_path / "single", clip_rows=(600,), supplemental_rows=(17,), padding_value=padding_value
    )
    for recording, workers, mode in (
        (clipped, 1, "serial"),
        (clipped, 3, "digest_scope_workers"),
        (single, 2, "driver_reads_workers_measure"),
    ):
        expected = _padding_expectation(recording, padding_value)
        summary, output_root = _produce(recording, tmp_path, f"pad_{workers}_{mode}.zarr", workers=workers)
        assert summary["pixel_read_mode"] == mode
        assert summary["candidate_status"] == "pixels_verified_candidate"
        assert summary["pixel_padding"] == expected, mode
        attrs = dict(output_root[eye_geometry_run_path(RUN_NAME)].attrs)
        assert attrs["run_provenance"]["params"]["pixel_padding"] == expected, mode
        # Provenance only: the scientific identity and recipe carry no padding.
        assert "pixel_padding" not in json.dumps(attrs["eye_geometry_scientific_identity"])
        assert "padding_nonzero" not in json.dumps(attrs["eye_geometry_scientific_identity"])
        source_root = zarr.open_group(str(recording.path), mode="r", use_consolidated=False)
        assert validate_eye_geometry_run(output_root, RUN_NAME, source_root=source_root) == ()

    # Plan (no pixels read): the geometric count only.
    assert _plan(clipped, tmp_path, monkeypatch, workers=1)["pixel_source"][
        "rows_with_out_of_frame_padding"
    ] == _padding_expectation(clipped, padding_value)["rows_with_out_of_frame_padding"]
    # verify-pixels serves every row and reports the same count.
    _patch_resolution(clipped, monkeypatch)
    verified = producer.verify_eye_geometry_pixels(
        clipped.path,
        subject_mask_bundle_id="bundle",
        pixel_reader_options={"acquisition_crop_reader_factory": SyntheticLumaFrameReader},
    )
    assert verified["status"] == "verified"
    assert verified["pixel_padding"] == _padding_expectation(clipped, padding_value)


def test_nonzero_padding_changes_no_array_value(tmp_path: Path) -> None:
    """Recipe C reads ``in_frame`` from geometry and excludes every pixel whose
    blur support reaches padding, so padding values cannot reach any result."""

    arrays = []
    for padding_value in (0, 200):
        recording = build_clipped_recording(tmp_path / str(padding_value), padding_value=padding_value)
        _summary, output_root = _produce(recording, tmp_path, f"values_{padding_value}.zarr", workers=1)
        arrays.append(_arrays(output_root))
    assert sorted(arrays[0]) == sorted(arrays[1])
    for name, values in arrays[0].items():
        assert arrays[1][name].tobytes() == values.tobytes(), name


@pytest.mark.parametrize(("visible", "hinted"), [(None, True), ("0", False)])
def test_refusal_says_cuda_visible_devices_narrows_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visible: str | None, hinted: bool
) -> None:
    recording = build_clipped_recording(tmp_path)
    probe = _Probe({**EXCLUSIVE, "cuda_visible_devices": visible})
    gate = _plan(recording, tmp_path, monkeypatch, workers=3, gpu_compute_mode_probe=probe)["parallelism"][
        "gpu_shared_mode"
    ]
    assert gate["decision"] == "refuse"
    assert ("set CUDA_VISIBLE_DEVICES to that GPU so only it is checked" in gate["message"]) is hinted
    _assert_remedies(gate["message"])
