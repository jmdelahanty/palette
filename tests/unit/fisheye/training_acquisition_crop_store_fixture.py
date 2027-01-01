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
from zarr.storage import MemoryStore

from fisheye.flow import chain, probes
from fisheye.shared.zarr.training_crop_materialization import (
    bind_training_crop_materialization,
    build_training_crop_materialization_binding,
    validate_sampled_acquisition_crop_hybrid_materialization,
)
from fisheye.shared.zarr.training_dataset_composition import (
    bind_training_dataset_composition,
)
from fisheye.training import training_crop_materialization_publication as crop_publication
from fisheye.utils import publish_training_crop_materialization

from tests.unit.fisheye import test_training_store_chain as chain_fixtures

CROP_RUN = "crop_acquisition_384_v1"
REAL_ATTRS_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "nov_2026_acquisition_crop_run_attrs_v1"
    / "crop_run_attributes.json"
)
REAL_CQP_SUMMARY_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "orange_crop_summary_cqp29_2026_12_07_v1"
    / "crop_external_summary.json"
)
CROP_VIDEO_DECODE_BACKEND = "pynvvc_luma_exact_gop1_seek_torch"
ROI_HW = (384, 384)
# The real recorder summary of a constant-QP recording (2026-12-07, QP 29).
REAL_CQP_SUMMARY = json.loads(REAL_CQP_SUMMARY_PATH.read_text(encoding="utf-8"))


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
    fallback_frame_count: int = 0,
    every_row_fallback: bool = False,
    lossy_qp: int | None = None,
    decode_backend: str = CROP_VIDEO_DECODE_BACKEND,
    crop_run: str = CROP_RUN,
) -> AcquisitionCropTrainingStore:
    """Make a reviewed training store and publish its acquisition crops into it.

    ``fallback_row=True`` marks the crop-video frame of the first reviewed row
    blank, so that row (and any other on the same frame) takes the full-frame
    fallback.  ``fallback_frame_count=k`` does the same for the first ``k``
    reviewed frames.  ``every_row_fallback=True`` marks the crop-video frame of every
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
    if fallback_frame_count:
        blank_frames = {
            acquisition_frames[int(frame)]
            for frame in sorted(set(reviewed_frames.tolist()))[:fallback_frame_count]
        }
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


# --- helpers shared by the pixel-contract test modules --------------------------------


def real_crop_run_attributes() -> dict:
    """The attributes of a real November 2026 acquisition-hybrid crop run (lossless, v1 map)."""

    return json.loads(REAL_ATTRS_PATH.read_text(encoding="utf-8"))


def open_crop_run(built: AcquisitionCropTrainingStore) -> zarr.Group:
    root = zarr.open_group(str(built.store), mode="r", use_consolidated=False)
    return root[f"crop_runs/{built.crop_run}"]


def assert_store_validates(built: AcquisitionCropTrainingStore) -> None:
    run = open_crop_run(built)
    validate_sampled_acquisition_crop_hybrid_materialization(run)
    bound = bind_training_crop_materialization(built.store, run_id=built.crop_run)
    assert dict(bound.binding) == build_training_crop_materialization_binding(run)
    composition = bind_training_dataset_composition(
        built.store,
        crop_run_id=built.crop_run,
        detect_run_id=built.detect_run,
        refined_run_id=built.refined_run,
    )
    assert composition.crop.binding == bound.binding
    gate_values = {**built.values, probes.GATE_EVIDENCE_KEY: built.gate}
    assert probes.training_store_crop_run(gate_values) == composition.binding["payload_digest"]


def memory_crop_run(attrs: dict, *, codes: list[int], with_roi_images: bool = True) -> zarr.Group:
    """An in-memory crop run carrying ``attrs`` and the arrays the run-level rule reads."""

    group = zarr.open_group(store=MemoryStore(), mode="w", zarr_format=3)
    group.attrs.update(attrs)
    if with_roi_images:
        group.create_array("roi_images", shape=(len(codes), 4, 4), dtype="uint8")
    group.create_array("pixel_source_codes", data=np.asarray(codes, dtype=np.uint8))
    return group


ROW_EVIDENCE_ARRAYS = (
    "fallback_reason_codes",
    "source_crop_meta_row_indices",
    "source_crop_video_frame_indices",
    "source_crop_local_frame_ids",
)


def memory_hybrid_crop_run(
    attrs: dict,
    *,
    codes: list[int],
    omit: tuple[str, ...] = (),
    **row_evidence: Any,
) -> zarr.Group:
    """``memory_crop_run`` plus the four per-row evidence arrays the writer stores.

    By default every array agrees with ``codes`` as the publication validator
    requires: a crop-video row (code 0) has fallback reason 0 and nonnegative
    crop-video lineage; any other row has reason 2 (``blank_crop_frame``) and
    lineage -1.  Pass an array by name to replace it (a list, or a numpy array
    to choose its dtype and length); name arrays in ``omit`` to leave them out.
    """

    unknown = (set(row_evidence) | set(omit)) - set(ROW_EVIDENCE_ARRAYS)
    if unknown:
        raise AssertionError(f"not row evidence arrays: {sorted(unknown)}")
    group = memory_crop_run(attrs, codes=codes)
    crop_video = np.asarray(codes) == 0
    rows = np.arange(len(codes), dtype=np.int64)
    defaults = {
        "fallback_reason_codes": np.where(crop_video, 0, 2).astype(np.uint8),
        "source_crop_meta_row_indices": np.where(crop_video, rows, -1),
        "source_crop_video_frame_indices": np.where(crop_video, rows + 7, -1),
        "source_crop_local_frame_ids": np.where(crop_video, rows + 100, -1),
    }
    for name, default in defaults.items():
        if name in omit:
            continue
        value = row_evidence.get(name, default)
        if not isinstance(value, np.ndarray):
            value = np.asarray(value, dtype=default.dtype)
        group.create_array(name, data=value)
    return group


# --- every piece of evidence the run-level rule reads, missing or contradicted -------


def _drop(path: tuple[str, ...]):
    def edit(attrs: dict) -> None:
        node = attrs
        for key in path[:-1]:
            node = node[key]
        node.pop(path[-1])

    return edit


def _set(path: tuple[str, ...], value):
    def edit(attrs: dict) -> None:
        node = attrs
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return edit


_ENCODER = ("acquisition_encoder_contract", "encoder")
_PIXEL = ("acquisition_encoder_contract", "source_pixel_contract")

_M, _C = "missing", "conflicting"
_NOT_ADMITTED, _MISSING, _CONFLICTING = (
    "compression_not_admitted", "evidence_missing", "evidence_conflicting"
)
_ENC = "acquisition_encoder_contract"
_ENC_E = f"{_ENC}.encoder"
_ENC_P = f"{_ENC}.source_pixel_contract"

# case: (edit, piece that must be named, its status, verdict)
_GAPS = {
    "schema missing": (_drop(("training_materialization_schema",)),
                       "training_materialization_schema", _M, _MISSING),
    "artifact class differs": (_set(("artifact_class",), "materialized_crops"),
                               "artifact_class", _C, _CONFLICTING),
    "not materialized": (_set(("crop_storage_mode",), "geometry_only"),
                         "crop_storage_mode", _C, _CONFLICTING),
    "storage mode missing": (_drop(("crop_storage_mode",)), "crop_storage_mode", _M, _MISSING),
    "source_pixels missing": (_drop(("source_pixels",)), "source_pixels", _M, _MISSING),
    "source_pixels is the lossy value": (
        _set(("source_pixels",), "cqp_acquisition_crop_or_explicit_full_frame_fallback"),
        "source_pixels", _C, _CONFLICTING),
    "source_pixels unknown": (_set(("source_pixels",), "acquisition_crop_or_something"),
                              "source_pixels", _C, _CONFLICTING),
    "range missing": (_drop(("source_pixel_range",)), "source_pixel_range", _M, _MISSING),
    "range limited": (_set(("source_pixel_range",), "16_235"), "source_pixel_range", _C, _CONFLICTING),
    "decode backend missing": (_drop(("decode_backend",)), "decode_backend", _M, _MISSING),
    "decode backend not pynvvc": (_set(("decode_backend",), "fake_exact_gop1"),
                                  "decode_backend", _C, _CONFLICTING),
    "no crop rows decoded": (_set(("decode_backend",), "not_run_no_acquisition_rows"),
                             "decode_backend", _C, _CONFLICTING),
    "decode evidence differs": (
        _set(("decode_evidence", "backend"), "pynvvc_luma_exact_gop1_seek_cupy"),
        "decode_evidence.backend", _C, _CONFLICTING),
    "decode evidence missing": (_drop(("decode_evidence",)), "decode_evidence.backend", _M, _MISSING),
    "encoder contract missing": (_drop((_ENC,)), f"{_ENC}.schema_id", _M, _MISSING),
    "encoder schema differs": (_set((_ENC, "schema_id"), "other"), f"{_ENC}.schema_id", _C, _CONFLICTING),
    "crop compression declared": (_set((_ENC, "crop_compression"), {"qp": 29}),
                                  "compression", _C, _NOT_ADMITTED),
    "codec differs": (_set((*_ENCODER, "codec"), "h264"), f"{_ENC_E}.codec", _C, _NOT_ADMITTED),
    "codec missing": (_drop((*_ENCODER, "codec")), f"{_ENC_E}.codec", _M, _NOT_ADMITTED),
    "encoder tuning lossy": (_set((*_ENCODER, "tuning"), "hq"), f"{_ENC_E}.tuning", _C, _NOT_ADMITTED),
    "rate control cqp": (_set((*_ENCODER, "rate_control_strategy"), "cqp"),
                         f"{_ENC_E}.rate_control_strategy", _C, _NOT_ADMITTED),
    "profile differs": (_set((*_ENCODER, "profile_name"), "external_crop_hevc_cqp_gop1"),
                        f"{_ENC_E}.profile_name", _C, _NOT_ADMITTED),
    "encoder qp nonzero": (_set((*_ENCODER, "qp"), 29), f"{_ENC_E}.qp", _C, _NOT_ADMITTED),
    "encoder qp missing": (_drop((*_ENCODER, "qp")), f"{_ENC_E}.qp", _M, _NOT_ADMITTED),
    "encoder qp as bool": (_set((*_ENCODER, "qp"), False), f"{_ENC_E}.qp", _C, _NOT_ADMITTED),
    "encoder gop not 1": (_set((*_ENCODER, "resolved_gop_length"), 25),
                          f"{_ENC_E}.resolved_gop_length", _C, _NOT_ADMITTED),
    "encoder gop missing": (_drop((*_ENCODER, "resolved_gop_length")),
                            f"{_ENC_E}.resolved_gop_length", _M, _NOT_ADMITTED),
    "encoder resizes": (_set((*_ENCODER, "resize_enabled"), True),
                        f"{_ENC_E}.resize_enabled", _C, _CONFLICTING),
    "encoder source format differs": (_set((*_ENCODER, "source_format"), "mono16"),
                                      f"{_ENC_E}.source_format", _C, _CONFLICTING),
    "pixel contract id differs": (_set((*_PIXEL, "id"), "orange.crop.mono16.v1"),
                                  f"{_ENC_P}.id", _C, _CONFLICTING),
    "pixel contract id missing": (_drop((*_PIXEL, "id")), f"{_ENC_P}.id", _M, _MISSING),
    "pixel value range differs": (_set((*_PIXEL, "value_range"), "16_235"),
                                  f"{_ENC_P}.value_range", _C, _CONFLICTING),
    "pixel verification missing": (_drop(("pixel_verification",)), "pixel_verification", _M, _MISSING),
    "pixel verification differs": (_set(("pixel_verification",), "sampled_rows_v1"),
                                   "pixel_verification", _C, _CONFLICTING),
    "code map missing": (_drop(("pixel_source_code_map",)), "pixel_source_code_map", _M, _MISSING),
    "code map differs": (
        _set(("pixel_source_code_map",),
             {"0": "acquisition_crop_video", "1": "sampled_images_full_fallback"}),
        "pixel_source_code_map", _C, _CONFLICTING),
}

EVIDENCE_GAPS = _GAPS
EVIDENCE_ENCODER_PIECE = _ENC_E
EVIDENCE_SOURCE_PIXEL_PIECE = _ENC_P


__all__ = [
    "AcquisitionCropTrainingStore",
    "CROP_RUN",
    "CROP_VIDEO_DECODE_BACKEND",
    "EVIDENCE_ENCODER_PIECE",
    "EVIDENCE_GAPS",
    "EVIDENCE_SOURCE_PIXEL_PIECE",
    "REAL_ATTRS_PATH",
    "REAL_CQP_SUMMARY",
    "ROW_EVIDENCE_ARRAYS",
    "assert_store_validates",
    "build_acquisition_crop_training_store",
    "crop_video_frame",
    "memory_crop_run",
    "memory_hybrid_crop_run",
    "open_crop_run",
    "real_crop_run_attributes",
]
