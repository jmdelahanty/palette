"""Build a training store whose crops come from the acquisition crop video.

Reusable by any test module::

    from tests.unit.fisheye.training_acquisition_crop_store_fixture import (
        build_acquisition_crop_training_store,
    )

    def test_something(tmp_path, monkeypatch):
        built = build_acquisition_crop_training_store(tmp_path, monkeypatch)
        built.store  # the <recording>_training.zarr, crops inside it

What is real: the store is made by the same code the ``training_store`` chain
runs (the detector binder, ``refine_detect`` review seed, the labeling backend
plus ``accept_detect_review``), and its crops by the chain's own
``publish_crops`` command line (argv taken from
``workflows/chains/training_store.json``), so ``resolve_acquisition_crop_source``,
the acquisition-hybrid writer, the atomic publication into the store and the
composition record are all production code.

What is not: the detector is the fake YOLO of the detection-publication tests,
the crop video is a placeholder file, and the GPU decode is a seam.  The
constant-QP recorder summary (``lossy_qp``) is a real one, copied read-only.
``decode_acquisition_crop_frames_exact`` needs PyNvVideoCodec and CUDA, so the
writer is handed a decoder that returns known 384x384 frames and reports the
backend name the real decoder records (``pynvvc_luma_exact_gop1_seek_torch``
unless ``decode_backend`` says otherwise).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from fisheye.flow import chain, probes
from fisheye.training import training_crop_materialization_publication as crop_publication
from fisheye.utils import publish_training_crop_materialization

from tests.unit.fisheye import test_training_store_chain as chain_fixtures

CROP_RUN = "crop_acquisition_384_v1"
REAL_CQP_SUMMARY_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "orange_crop_summary_cqp29_2026_12_07_v1"
    / "crop_external_summary.json"
)
CROP_VIDEO_DECODE_BACKEND = "pynvvc_luma_exact_gop1_seek_torch"
ROI_HW = (384, 384)


@dataclass(frozen=True)
class AcquisitionCropTrainingStore:
    store: Path
    recording_dir: Path
    crop_run: str
    detect_run: str
    refined_run: str
    values: dict[str, str]
    gate: str
    decoded_frames: dict[int, np.ndarray]
    crop_run_attributes: dict[str, Any]


def crop_video_frame(index: int) -> np.ndarray:
    """The pixels the fake decoder returns for crop-video frame ``index``."""

    frame = np.arange(ROI_HW[0] * ROI_HW[1], dtype=np.uint32).reshape(ROI_HW)
    return ((frame + 37 * (index + 1)) % 251).astype(np.uint8)


def _write_recording(
    recording: Path,
    *,
    acquisition_frames: list[int],
    blank_frames: set[int],
    lossy_qp: int | None,
) -> dict[str, Path]:
    derived = recording / "derived" / "external_crop_recorder"
    derived.mkdir(parents=True)
    video = derived / "camera_crop_external.mp4"
    metadata = derived / "camera_crop_meta.csv"
    summary = derived / "camera_crop_external_summary.json"
    video.write_bytes(b"acquisition-crop-video-placeholder")
    rows = [
        "recording_frame_id,crop_video_frame_index,local_frame_id,has_detection,"
        "blank_frame,crop_x,crop_y,crop_w,crop_h,detection_x,detection_y,"
        "detection_w,detection_h"
    ]
    for index, frame in enumerate(acquisition_frames):
        blank = 1 if frame in blank_frames else 0
        # recording_frame_id is one-based; the window covers the whole frame.
        rows.append(f"{frame + 1},{index},{100 + index},1,{blank},-100,-100,384,384,0,0,1,1")
    metadata.write_text("\n".join(rows) + "\n", encoding="utf-8")
    encoder: dict[str, Any] = {
        "codec": "hevc",
        "tuning": "lossless",
        "rate_control_strategy": "lossless",
        "profile_name": "external_crop_hevc_lossless_gop1",
        "qp": 0,
        "resize_enabled": False,
        "requested_gop_length": 25,
        "resolved_gop_length": 1,
        "source_format": "mono8",
        "output_width": 384,
        "output_height": 384,
    }
    document: dict[str, Any] = {
        "schema_id": "orange.external_recorder.summary",
        "schema_version": 1,
        "frames_encoded": len(acquisition_frames),
        "encode_dropped": 0,
        "worker_failed": False,
        "video_metadata": {
            "encoder": encoder,
            "source_pixel_contract": {
                "id": "orange.crop.mono8.v1",
                "dtype": "uint8",
                "value_range": "0_255",
                "pixel_format": "mono8",
                "memory_layout": "HxW",
                "width": 384,
                "height": 384,
                "encoded_color_range": "pc",
            },
        },
    }
    if lossy_qp is not None:
        # A real recorder summary of a constant-QP recording (2026-12-07,
        # QP 29), copied read-only into tests/fixtures.  Only frames_encoded
        # is changed, to match this fixture's crop metadata; any QP other than
        # 29 is written into its three QP fields.
        document = json.loads(REAL_CQP_SUMMARY_PATH.read_text(encoding="utf-8"))
        document["frames_encoded"] = len(acquisition_frames)
        if lossy_qp != 29:
            document["rate_control"]["const_qp"] = lossy_qp
            document["video_metadata"]["encoder"]["qp"] = lossy_qp
            document["video_metadata"]["encoder"]["quality_value"] = lossy_qp
    summary.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
    (recording / "recording_manifest.json").write_text(
        json.dumps(
            {
                "video_streams": {
                    "streams": {
                        "crop": {
                            "video": str(video.relative_to(recording)),
                            "metadata": str(metadata.relative_to(recording)),
                            "summary": str(summary.relative_to(recording)),
                            "width": 384,
                            "height": 384,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return {"video": video, "metadata": metadata, "summary": summary}


def build_acquisition_crop_training_store(
    tmp_path: Path,
    monkeypatch: Any,
    *,
    fallback_row: bool = False,
    every_row_fallback: bool = False,
    lossy_qp: int | None = None,
    decode_backend: str = CROP_VIDEO_DECODE_BACKEND,
    crop_run: str = CROP_RUN,
) -> AcquisitionCropTrainingStore:
    """Make a reviewed training store and publish its acquisition crops into it.

    ``fallback_row=True`` marks the crop-video frame of the first reviewed row
    blank, so that row (and any other on the same frame) takes the full-frame
    fallback.  ``every_row_fallback=True`` marks the crop-video frame of every
    reviewed row blank, so no row comes from the crop video.  ``lossy_qp``
    makes the crop video a
    ``palette.orange_crop_cqp_gop1.v1`` constant-QP source whose recorder
    summary is the real 2026-12-07 QP-29 summary in tests/fixtures.  Registry writes are
    disabled for the duration of the test.
    """

    monkeypatch.setenv("PALETTE_REGISTRY_PATH", str(tmp_path / "registry_must_not_be_opened.sqlite"))
    monkeypatch.setenv("PALETTE_DISABLE_REGISTRY_WRITES", "1")
    store, spec_path = chain_fixtures._store_with_detector_run(tmp_path, monkeypatch)
    chain_fixtures._seed_review(store)
    chain_fixtures._review_and_accept(store, monkeypatch)

    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    acquisition_frames = [
        int(value) for value in np.asarray(root["raw_video/original_frame_indices"][:])
    ]
    reviewed_frames = np.asarray(
        root[f"refined_detect_runs/{chain_fixtures.REFINED_RUN}/instances/frame_indices"][:],
        dtype=np.int64,
    )
    if reviewed_frames.size == 0:
        raise AssertionError("The chain fixture produced no reviewed rows to crop.")
    blank_frames = (
        {acquisition_frames[int(reviewed_frames.min())]} if fallback_row else set()
    )
    if every_row_fallback:
        blank_frames = {acquisition_frames[int(frame)] for frame in reviewed_frames}
    recording = tmp_path / "recording"
    paths = _write_recording(
        recording,
        acquisition_frames=acquisition_frames,
        blank_frames=blank_frames,
        lossy_qp=lossy_qp,
    )
    values = {
        **chain_fixtures._values(store, spec_path),
        "crop_run": crop_run,
        "recording_dir": str(recording),
        "crop_video_path": str(paths["video"]),
        "crop_metadata_path": str(paths["metadata"]),
        "crop_summary_path": str(paths["summary"]),
    }
    gate = probes.detection_review_approved(values)

    decoded: dict[int, np.ndarray] = {}

    def decoder(
        _video_path: Path,
        frame_indices: list[int],
        *,
        expected_shape_hw: tuple[int, int],
        gpu_id: int,
    ) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
        assert expected_shape_hw == ROI_HW
        if not frame_indices:
            # What the real decoder returns when no row comes from the crop video.
            return {}, {"backend": "not_run_no_acquisition_rows", "seek_count": 0}
        frames = {int(index): crop_video_frame(int(index)) for index in sorted(set(frame_indices))}
        decoded.update(frames)
        return frames, {
            "backend": decode_backend,
            "gpu_id": int(gpu_id),
            "seek_count": len(frames),
            "decoded_packet_count_total": len(frames),
            "elapsed_seconds": 0.0,
            "exact_frame_proof": "test_decoder_seam",
        }

    monkeypatch.setattr(
        crop_publication,
        "write_sampled_acquisition_crop_hybrid",
        functools.partial(crop_publication.write_sampled_acquisition_crop_hybrid, decoder=decoder),
    )
    definition = chain.parse_definition(json.loads(chain_fixtures.DEFINITION_PATH.read_text()))
    payload = chain.job_argv(definition.step("publish_crops"), values)
    argv = payload[payload.index("--") + 1 :]
    assert argv[:2] == ["-m", "fisheye.utils.publish_training_crop_materialization"]
    scratch = tmp_path / "node-scratch"
    scratch.mkdir()
    argv = [str(scratch) if entry == chain.NODE_SCRATCH_PLACEHOLDER else entry for entry in argv[2:]]
    assert publish_training_crop_materialization.main(argv) == 0
    receipt = json.loads((store / "crop_runs" / crop_run / "zarr.json").read_text())
    return AcquisitionCropTrainingStore(
        store=store,
        recording_dir=recording,
        crop_run=crop_run,
        detect_run=chain_fixtures.DETECT_RUN,
        refined_run=chain_fixtures.REFINED_RUN,
        values=values,
        gate=gate,
        decoded_frames=decoded,
        crop_run_attributes=receipt["attributes"],
    )


__all__ = [
    "AcquisitionCropTrainingStore",
    "CROP_RUN",
    "CROP_VIDEO_DECODE_BACKEND",
    "build_acquisition_crop_training_store",
    "crop_video_frame",
]
