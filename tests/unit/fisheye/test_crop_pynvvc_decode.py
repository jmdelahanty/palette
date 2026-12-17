"""PyNvVideoCodec luma decode for materialized and live external-video crops.

Covers the port of ``tracking/crop.py`` and ``CropImageSource`` GPU decode from
Decord to the shared PyNvVideoCodec Y-plane cropper, the pixel contracts those
paths record, and the CPU (OpenCV) refusal for streams not tagged full range.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared import flat_roi_cache as flat_cache_mod
from fisheye.shared.flat_roi_cache import (
    PynvvcLumaSequentialCropper,
    iter_pynvvc_luma_roi_batches,
)
from fisheye.shared.roi_pixel_contract import (
    crop_image_source_live_pixel_contract,
    crop_run_pixel_contract,
)
from fisheye.tracking import crop as crop_mod


def _frames(count: int, height: int = 8, width: int = 10) -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 256, size=(height, width), dtype=np.uint8) for _ in range(count)]
    # Values a limited-range remap would move: keep them in every frame.
    for frame in frames:
        frame[0, :4] = (0, 16, 235, 255)
    return frames


class _FakeLumaReader:
    """NV12-shaped CPU tensors: Y plane then neutral chroma rows."""

    opened = 0

    def __init__(self, frames: list[np.ndarray]) -> None:
        import torch

        type(self).opened += 1
        self.source_height = int(frames[0].shape[0])
        self.source_width = int(frames[0].shape[1])
        uv = np.full((self.source_height // 2, self.source_width), 128, dtype=np.uint8)
        self._frames = [torch.from_numpy(np.vstack([f, uv])) for f in frames]
        self.closed = False

    def iter_frames(self):
        yield from self._frames

    def close(self) -> None:
        self.closed = True


def _patch_reader(monkeypatch: pytest.MonkeyPatch, frames: list[np.ndarray]) -> type[_FakeLumaReader]:
    class _Reader(_FakeLumaReader):
        opened = 0

    monkeypatch.setattr(flat_cache_mod, "_open_pynvvc_luma_reader", lambda _path: _Reader(frames))
    return _Reader


def _reference_crop(frame: np.ndarray, x1: int, y1: int, roi_hw: tuple[int, int]) -> np.ndarray:
    roi_h, roi_w = roi_hw
    out = np.zeros((roi_h, roi_w), dtype=np.uint8)
    height, width = frame.shape
    vy1, vy2 = max(0, y1), min(height, y1 + roi_h)
    vx1, vx2 = max(0, x1), min(width, x1 + roi_w)
    if vy2 > vy1 and vx2 > vx1:
        out[vy1 - y1 : vy2 - y1, vx1 - x1 : vx2 - x1] = frame[vy1:vy2, vx1:vx2]
    return out


def _collect(batches, rows: int, roi_hw: tuple[int, int]) -> tuple[np.ndarray, list[np.ndarray]]:
    out = np.full((rows, *roi_hw), 77, dtype=np.uint8)
    seen: list[np.ndarray] = []
    for row_ids, crops, decode_s, crop_s in batches:
        assert decode_s >= 0.0 and crop_s >= 0.0
        assert crops.dtype.is_floating_point is False
        out[row_ids] = crops.cpu().numpy()
        seen.append(row_ids)
    return out, seen


def test_iter_pynvvc_luma_roi_batches_crops_y_plane_exactly_with_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = _frames(6)
    reader_cls = _patch_reader(monkeypatch, frames)
    # Unsorted frames, two rows on frame 4, a frame-0 row, edge rows needing padding.
    frame_indices = np.array([4, 1, 4, 0, 5, 2], dtype=np.int64)
    coords = np.array([[0, 0], [-2, -1], [7, 5], [3, 2], [8, 6], [1, 1]], dtype=np.int32)
    roi = (4, 4)

    out, seen = _collect(
        iter_pynvvc_luma_roi_batches(
            "unused.mp4",
            frame_indices=frame_indices,
            roi_coordinates_full=coords,
            roi_shape=roi,
            video_shape=(8, 10),
            frames_per_batch=2,
        ),
        rows=len(frame_indices),
        roi_hw=roi,
    )

    for row, (frame_idx, (x1, y1)) in enumerate(zip(frame_indices, coords)):
        np.testing.assert_array_equal(out[row], _reference_crop(frames[frame_idx], x1, y1, roi))
    # Five frames carry rows (0, 1, 2, 4, 5): batches of at most two frames.
    assert [sorted(ids.tolist()) for ids in seen] == [[1, 3], [0, 2, 5], [4]]
    assert reader_cls.opened == 1


def test_iter_pynvvc_luma_roi_batches_refuses_short_video(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reader(monkeypatch, _frames(3))
    with pytest.raises(RuntimeError, match="ended after 3 decoded frames.*require frame 5"):
        list(
            iter_pynvvc_luma_roi_batches(
                "short.mp4",
                frame_indices=np.array([1, 5], dtype=np.int64),
                roi_coordinates_full=np.zeros((2, 2), dtype=np.int32),
                roi_shape=(2, 2),
                video_shape=(8, 10),
                frames_per_batch=8,
            )
        )


def test_iter_pynvvc_luma_roi_batches_refuses_shape_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reader(monkeypatch, _frames(2))
    with pytest.raises(ValueError, match=r"decoded shape \(8, 10\).*\(8, 12\)"):
        list(
            iter_pynvvc_luma_roi_batches(
                "wrong.mp4",
                frame_indices=np.array([0], dtype=np.int64),
                roi_coordinates_full=np.zeros((1, 2), dtype=np.int32),
                roi_shape=(2, 2),
                video_shape=(8, 12),
                frames_per_batch=1,
            )
        )


def test_iter_pynvvc_luma_roi_batches_rejects_negative_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reader(monkeypatch, _frames(2))
    with pytest.raises(ValueError, match="Negative source-video frame index -1"):
        list(
            iter_pynvvc_luma_roi_batches(
                "neg.mp4",
                frame_indices=np.array([-1], dtype=np.int64),
                roi_coordinates_full=np.zeros((1, 2), dtype=np.int32),
                roi_shape=(2, 2),
                video_shape=(8, 10),
                frames_per_batch=1,
            )
        )


def test_sequential_cropper_continues_forward_and_reopens_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = _frames(8)
    reader_cls = _patch_reader(monkeypatch, frames)
    cropper = PynvvcLumaSequentialCropper("live.mp4", video_shape=(8, 10))
    roi = (3, 3)

    def read(frame_list: list[int]) -> np.ndarray:
        fi = np.asarray(frame_list, dtype=np.int64)
        coords = np.tile(np.array([[1, 2]], dtype=np.int32), (len(fi), 1))
        out, _ = _collect(
            cropper.iter_batches(
                frame_indices=fi, roi_coordinates_full=coords, roi_shape=roi, frames_per_batch=4
            ),
            rows=len(fi),
            roi_hw=roi,
        )
        for row, frame_idx in enumerate(fi):
            np.testing.assert_array_equal(out[row], _reference_crop(frames[frame_idx], 1, 2, roi))
        return out

    read([0, 1, 2])
    read([3, 5])
    assert reader_cls.opened == 1
    read([2, 4])
    assert reader_cls.opened == 2
    cropper.close()


def test_crop_run_pixel_contract_records_pynvvc_for_new_gpu_runs() -> None:
    contract = crop_run_pixel_contract(
        crop_storage_mode="materialized",
        video_source_type="external",
        acceleration="gpu",
        decode_backend="pynvvc_luma",
    )
    assert contract["name"] == "orange_mono_pynvvc_luma_uint8_v1"
    assert contract["source_pixels"] == "raw_camera_video"
    assert contract["decode_backend"] == "pynvvc_luma"


def test_crop_run_pixel_contract_still_infers_historical_decord_gpu_runs() -> None:
    # Historical external GPU runs (2026-02) used Decord; attr-only inference
    # without a decode backend must keep describing them as Decord pixels.
    contract = crop_run_pixel_contract(
        crop_storage_mode="materialized",
        video_source_type="external",
        acceleration="gpu",
    )
    assert contract["name"] == "decord_rgb_channel_mean_uint8"
    cpu = crop_run_pixel_contract(
        crop_storage_mode="materialized",
        video_source_type="external",
        acceleration="cpu",
        decode_backend="opencv",
    )
    assert cpu["name"] == "opencv_bgr2gray_uint8"


def test_crop_run_pixel_contract_rejects_unknown_decode_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported crop-run decode backend"):
        crop_run_pixel_contract(
            crop_storage_mode="materialized",
            video_source_type="external",
            acceleration="gpu",
            decode_backend="pynvvc",
        )


def test_live_gpu_contract_is_pynvvc_luma() -> None:
    contract = crop_image_source_live_pixel_contract(
        frame_source_kind="source_video_path",
        roi_live_acceleration_effective="gpu",
    )
    assert contract["name"] == "orange_mono_pynvvc_luma_uint8_v1"
    assert contract["source_pixels"] == "raw_camera_video"


@pytest.mark.parametrize("color_range", ["tv", "unknown"])
def test_cpu_decode_refuses_streams_not_tagged_full_range(color_range: str) -> None:
    with pytest.raises(RuntimeError, match=f"color_range is '{color_range}', not 'pc'"):
        crop_mod._require_cpu_decode_pixel_safe("clip.mp4", color_range)


def test_cpu_decode_allows_full_range_tag() -> None:
    crop_mod._require_cpu_decode_pixel_safe("clip.mp4", "pc")


def test_check_gpu_crop_available_requires_pynvvc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(crop_mod, "_TORCH_AVAILABLE", True)
    monkeypatch.setattr(crop_mod, "_PYNVVC_AVAILABLE", False)
    assert crop_mod.check_gpu_crop_available() == (False, "PyNvVideoCodec not installed")


def test_crop_module_does_not_import_decord() -> None:
    assert not hasattr(crop_mod, "decord")
    assert not hasattr(crop_mod, "VideoReader")


def test_materialize_external_roi_cache_gpu_writes_luma_crops_and_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = _frames(5)
    _patch_reader(monkeypatch, frames)
    monkeypatch.setattr(crop_mod, "check_gpu_crop_available", lambda: (True, "available"))
    monkeypatch.setattr(
        crop_mod,
        "_probe_source_video_color_range",
        lambda _path: ("tv", {"video_color_range": "tv", "source_video_colorimetry_source": "ffprobe_stream"}),
    )
    frame_indices = np.array([3, 0, 3, 4], dtype=np.int64)
    coords = np.array([[0, 0], [6, 4], [-1, -1], [2, 3]], dtype=np.int32)
    roi = (4, 4)

    result = crop_mod.materialize_external_roi_cache(
        cache_path=tmp_path / "cache.zarr",
        video_path=tmp_path / "source.mp4",
        frame_indices=frame_indices,
        roi_coordinates_full=coords,
        roi_sz=roi,
        video_shape=(8, 10),
        write_backend="standard",
        gpu_chunk_frames=2,
    )

    assert result["acceleration"] == "gpu"
    assert result["roi_pixel_contract_name"] == "orange_mono_pynvvc_luma_uint8_v1"
    cache = zarr.open_group(str(tmp_path / "cache.zarr"), mode="r", use_consolidated=False)
    stored = np.asarray(cache["roi_images"][:])
    for row, (frame_idx, (x1, y1)) in enumerate(zip(frame_indices, coords)):
        np.testing.assert_array_equal(stored[row], _reference_crop(frames[frame_idx], x1, y1, roi))
    assert cache.attrs["roi_pixel_contract"]["source_pixels"] == "raw_camera_video"
    assert cache.attrs["source_video_color_range_observed"] == "tv"
    assert cache.attrs["video_color_range"] == "tv"


def test_materialize_external_roi_cache_cpu_refuses_tv_tagged_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        crop_mod, "_probe_source_video_color_range", lambda _path: ("tv", {"video_color_range": "tv"})
    )

    def _no_cpu_decode(*_args, **_kwargs):
        raise AssertionError("OpenCV decode must not run for a tv-tagged source")

    monkeypatch.setattr(crop_mod, "crop_batch_cpu_from_top_left", _no_cpu_decode)
    with pytest.raises(RuntimeError, match="CPU \\(OpenCV\\) crop decode refused"):
        crop_mod.materialize_external_roi_cache(
            cache_path=tmp_path / "cache.zarr",
            video_path=tmp_path / "source.mp4",
            frame_indices=np.array([0], dtype=np.int64),
            roi_coordinates_full=np.zeros((1, 2), dtype=np.int32),
            roi_sz=(4, 4),
            video_shape=(8, 10),
            write_backend="standard",
            prefer_gpu=False,
        )
    assert not (tmp_path / "cache.zarr").exists()


def _write_lossless_video(tmp_path: Path, frames: list[np.ndarray], color_range: str) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required to synthesize the test video")
    height, width = frames[0].shape
    raw = tmp_path / f"frames_{color_range}.yuv"
    with raw.open("wb") as handle:
        for frame in frames:
            handle.write(np.asarray(frame, dtype=np.uint8).tobytes())
            handle.write(np.full((height // 2, width // 2), 128, dtype=np.uint8).tobytes() * 2)
    video = tmp_path / f"full_range_{color_range}.mp4"
    head = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{width}x{height}", "-r", "1",
        "-i", str(raw), "-frames:v", str(len(frames)),
    ]
    tail = ["-pix_fmt", "yuv420p", "-color_range", color_range, str(video)]
    encoders = (
        ["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0"],
        # Lossless NVENC HEVC, the same codec family the Orange cameras write.
        ["-c:v", "hevc_nvenc", "-tune", "lossless"],
    )
    errors = []
    for encoder in encoders:
        completed = subprocess.run(head + encoder + tail, check=False, capture_output=True, text=True)
        if completed.returncode == 0:
            return video
        errors.append(completed.stderr.strip())
    pytest.skip(f"ffmpeg could not synthesize a lossless test video: {errors}")


@pytest.mark.gpu
@pytest.mark.parametrize("color_range", ["tv", "pc"])
def test_real_pynvvc_crops_match_source_y_plane_for_both_range_tags(
    tmp_path: Path,
    color_range: str,
) -> None:
    frames = _frames(4, height=192, width=256)
    video = _write_lossless_video(tmp_path, frames, color_range)
    try:
        from fisheye.shared.pynvvc_luma_rgb import PynvvcLumaRgbReader

        PynvvcLumaRgbReader(video, start_frame=0, gpu_id=0).close()
    except Exception as exc:
        pytest.skip(f"PyNvVideoCodec GPU reader is unavailable: {exc}")

    frame_indices = np.array([0, 1, 3, 3], dtype=np.int64)
    coords = np.array([[0, 0], [100, 60], [-8, -8], [240, 180]], dtype=np.int32)
    roi = (24, 24)
    out, _ = _collect(
        iter_pynvvc_luma_roi_batches(
            video,
            frame_indices=frame_indices,
            roi_coordinates_full=coords,
            roi_shape=roi,
            video_shape=(192, 256),
            frames_per_batch=2,
        ),
        rows=len(frame_indices),
        roi_hw=roi,
    )
    expected = np.stack(
        [_reference_crop(frames[f], x, y, roi) for f, (x, y) in zip(frame_indices, coords)]
    )
    np.testing.assert_array_equal(out, expected)
    assert crop_mod._probe_source_video_color_range(video)[0] == color_range

    # Decode sequentially with OpenCV (no seeking) to isolate range handling.
    import cv2

    capture = cv2.VideoCapture(str(video))
    opencv_frames = []
    for _ in frames:
        ok, bgr = capture.read()
        assert ok
        opencv_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    capture.release()
    if color_range == "pc":
        # A full-range tag is the only case where OpenCV reproduces the Y plane.
        for decoded, source in zip(opencv_frames, frames):
            np.testing.assert_array_equal(decoded, source)
    else:
        assert any(not np.array_equal(d, f) for d, f in zip(opencv_frames, frames))
