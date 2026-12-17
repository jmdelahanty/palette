"""Background run computed from a recording's own video keyframes."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.preprocessing import video_keyframe_median_background as stage
from fisheye.shared.zarr_helpers import consolidate_metadata_capture_expected_warnings
from fisheye.shared.zarr_run_completion import resolve_latest_complete_run_name

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required to encode and decode the test video",
)

CAMERA = "2010093"
SHAPE = (64, 96)
GOP = 5
FRAMES = 60


def _frame(index: int) -> np.ndarray:
    """A flat level that identifies the frame, with a fixed bright square."""

    image = np.full(SHAPE, 40 + 2 * index, dtype=np.uint8)
    image[8:24, 8:24] = 200
    return image


def _recording(tmp_path: Path, *, with_video: bool) -> Path:
    recording_dir = tmp_path / "rec"
    folder = recording_dir / "cams" / "acquisition" / "external_recorder"
    folder.mkdir(parents=True)
    (recording_dir / "recording_manifest.json").write_text(json.dumps({"camera_id": CAMERA}))
    video = folder / f"Cam{CAMERA}_external.mp4"
    if with_video:
        raw = b"".join(_frame(i).tobytes() for i in range(FRAMES))
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                "-s", f"{SHAPE[1]}x{SHAPE[0]}", "-r", "30", "-i", "-",
                # Motion JPEG: full-range yuvj420p like Orange's recorder output, and
                # available in every ffmpeg build. Every frame is a keyframe.
                "-c:v", "mjpeg", "-q:v", "1", "-pix_fmt", "yuvj420p", str(video),
            ],
            input=raw,
            check=True,
        )
    else:
        video.write_bytes(b"not decoded in this test")
    (folder / f"Cam{CAMERA}_external_keyframes.json").write_text(
        json.dumps(
            {
                "fps": 30,
                "total_frames": FRAMES,
                "keyframe_video_frame_indices": list(range(0, FRAMES, 1 if with_video else GOP)),
            }
        )
    )
    zarr_path = recording_dir / "zarr" / "rec_analysis.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3, use_consolidated=False)
    root.create_group("raw_video")
    consolidate_metadata_capture_expected_warnings(zarr_path)
    return recording_dir


def test_keyframes_are_spread_evenly_and_include_both_ends_of_the_window() -> None:
    keyframes = list(range(0, 1000, 25))

    assert stage.select_keyframes(keyframes, count=5) == (0, 250, 500, 725, 975)
    assert stage.select_keyframes(keyframes, count=3, first_frame=110, last_frame=410) == (125, 275, 400)


def test_a_window_with_too_few_keyframes_is_refused() -> None:
    with pytest.raises(ValueError, match="holds 4 keyframes"):
        stage.select_keyframes(list(range(0, 1000, 25)), count=5, first_frame=0, last_frame=75)
    with pytest.raises(ValueError, match="at least 3"):
        stage.select_keyframes([0, 25], count=2)


def test_the_downsampled_copy_is_640_square_uint8() -> None:
    image = np.arange(1280 * 1280, dtype=np.uint32).reshape(1280, 1280) % 251
    ds = stage.downsample_background(image.astype(np.uint8))

    assert ds.shape == (640, 640) and ds.dtype == np.uint8
    with pytest.raises(ValueError, match="2-D uint8"):
        stage.downsample_background(image.astype(np.float32))


def test_the_run_holds_both_rasters_and_becomes_latest(tmp_path: Path) -> None:
    root = zarr.open_group(str(tmp_path / "a.zarr"), mode="w", zarr_format=3, use_consolidated=False)
    image = (np.arange(128 * 128).reshape(128, 128) % 200).astype(np.uint8)
    source = {"source_frame_indices": [0, 25, 50], "total_frames": 60, "video_relative_path": "v.mp4"}

    run_name = stage.write_video_keyframe_median_background(
        root, background_full=image, source=source, parameters={"method": stage.METHOD}
    )

    parent = root["background_runs"]
    assert run_name.startswith("background_video_keyframe_median_")
    assert resolve_latest_complete_run_name(parent, legacy_default=False) == run_name
    group = parent[run_name]
    assert np.array_equal(group["background_full"][:], image)
    assert np.array_equal(group["background_ds"][:], stage.downsample_background(image))
    attrs = dict(group.attrs)
    assert attrs["method"] == "video_keyframe_median" and attrs["n_frames_used"] == 3
    assert attrs["source_frame_indices"] == [0, 25, 50]
    assert attrs["background_source"] == "recording_video_keyframes"


def test_a_video_that_is_not_full_range_luma_is_refused(tmp_path: Path, monkeypatch) -> None:
    recording_dir = _recording(tmp_path, with_video=False)
    monkeypatch.setattr(
        stage,
        "probe_video",
        lambda path: {"pix_fmt": "yuv420p", "width": 96, "height": 64, "nb_frames": FRAMES},
    )

    with pytest.raises(ValueError, match="not a full-range luma source"):
        stage.plan_recording(recording_dir, count=5)


def test_a_keyframe_list_that_disagrees_with_the_video_is_refused(tmp_path: Path, monkeypatch) -> None:
    recording_dir = _recording(tmp_path, with_video=False)
    monkeypatch.setattr(
        stage,
        "probe_video",
        lambda path: {"pix_fmt": "yuvj420p", "width": 96, "height": 64, "nb_frames": FRAMES + 1},
    )

    with pytest.raises(ValueError, match="frame count disagrees"):
        stage.plan_recording(recording_dir, count=5)


def test_the_median_of_the_sampled_keyframes_is_published(tmp_path: Path, monkeypatch) -> None:
    recording_dir = _recording(tmp_path, with_video=False)
    monkeypatch.setattr(
        stage,
        "probe_video",
        lambda path: {"pix_fmt": "yuvj420p", "width": SHAPE[1], "height": SHAPE[0], "nb_frames": FRAMES},
    )

    def fake_decode(video_path, *, declared_keyframes, wanted, shape_hw, threads=4, report=None):
        return np.stack([_frame(index) for index in wanted]), "sha256:" + "ab" * 32

    monkeypatch.setattr(stage, "decode_keyframes", fake_decode)

    result = stage.compute_recording(recording_dir, count=5, first_frame=10, last_frame=55, window_note="adaptation")

    assert result["status"] == "written" and result["selected_as_latest"] is True
    assert result["source_frame_indices"] == [10, 20, 35, 45, 55]
    published = zarr.open_group(str(recording_dir / "zarr" / "rec_analysis.zarr"), mode="r", use_consolidated=True)
    group = published["background_runs"][result["run_name"]]
    # Median over frames 10, 20, 35, 45, 55 is frame 35's level; the square is constant.
    assert np.array_equal(group["background_full"][:], _frame(35))
    assert group["background_ds"].shape == (640, 640)
    assert group.attrs["parameters"]["window_note"] == "adaptation"
    assert group.attrs["video_keyframe_median"]["decoded_keyframes_sha256"] == "sha256:" + "ab" * 32


def test_the_dry_run_command_writes_nothing(tmp_path: Path, monkeypatch, capsys) -> None:
    recording_dir = _recording(tmp_path, with_video=False)
    monkeypatch.setattr(
        stage,
        "probe_video",
        lambda path: {"pix_fmt": "yuvj420p", "width": SHAPE[1], "height": SHAPE[0], "nb_frames": FRAMES},
    )

    assert stage.main([str(recording_dir), "--keyframes", "3", "--dry-run"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "would_write" and report["source_frame_indices"] == [0, 30, 55]
    root = zarr.open_group(str(recording_dir / "zarr" / "rec_analysis.zarr"), mode="r", use_consolidated=False)
    assert "background_runs" not in root


@needs_ffmpeg
def test_decoding_returns_exactly_the_wanted_keyframes(tmp_path: Path) -> None:
    recording_dir = _recording(tmp_path, with_video=True)
    video = recording_dir / "cams" / "acquisition" / "external_recorder" / f"Cam{CAMERA}_external.mp4"
    declared = list(range(FRAMES))

    probe = stage.probe_video(video)
    stack, digest = stage.decode_keyframes(
        video, declared_keyframes=declared, wanted=[5, 30, 55], shape_hw=SHAPE
    )

    assert probe["pix_fmt"] == "yuvj420p" and probe["nb_frames"] == FRAMES
    assert digest.startswith("sha256:")
    # Full range in and out: each frame's own level comes back (JPEG is near-exact
    # on flat images), so the right pictures were picked and no range was rescaled.
    for row, index in enumerate([5, 30, 55]):
        assert np.abs(stack[row].astype(int) - _frame(index).astype(int)).max() <= 3
        assert abs(int(stack[row][40, 60]) - (40 + 2 * index)) <= 1
    with pytest.raises(ValueError, match="not a declared keyframe"):
        stage.decode_keyframes(video, declared_keyframes=declared[::2], wanted=[7], shape_hw=SHAPE)


@needs_ffmpeg
def test_a_video_with_fewer_keyframes_than_declared_fails(tmp_path: Path) -> None:
    recording_dir = _recording(tmp_path, with_video=True)
    video = recording_dir / "cams" / "acquisition" / "external_recorder" / f"Cam{CAMERA}_external.mp4"
    declared = list(range(FRAMES * 2))  # twice as many as the video holds

    with pytest.raises(RuntimeError, match="decoding stopped"):
        stage.decode_keyframes(video, declared_keyframes=declared, wanted=[FRAMES * 2 - 1], shape_hw=SHAPE)


@needs_ffmpeg
def test_decoding_leaves_the_callers_standard_input_alone(tmp_path: Path) -> None:
    """A loop that feeds recording names on stdin must still see them after a decode."""

    recording_dir = _recording(tmp_path, with_video=True)
    video = recording_dir / "cams" / "acquisition" / "external_recorder" / f"Cam{CAMERA}_external.mp4"
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from fisheye.preprocessing import video_keyframe_median_background as stage\n"
        f"stage.probe_video(Path({str(video)!r}))\n"
        f"stage.decode_keyframes(Path({str(video)!r}), declared_keyframes=list(range({FRAMES})), "
        f"wanted=[0, 30, 59], shape_hw={SHAPE!r})\n"
        "sys.stdout.write(sys.stdin.read())\n"
    )
    import sys

    out = subprocess.run(
        [sys.executable, "-c", script], input=b"next recording\n", capture_output=True, check=True
    ).stdout

    assert out == b"next recording\n"


def _fake_video(monkeypatch, *, pix_fmt: str = "yuvj420p") -> None:
    monkeypatch.setattr(
        stage,
        "probe_video",
        lambda path: {"pix_fmt": pix_fmt, "width": SHAPE[1], "height": SHAPE[0], "nb_frames": FRAMES},
    )

    def fake_decode(video_path, *, declared_keyframes, wanted, shape_hw, threads=4, report=None):
        return np.stack([_frame(index) for index in wanted]), "sha256:" + "cd" * 32

    monkeypatch.setattr(stage, "decode_keyframes", fake_decode)


def _open_for_import(recording_dir: Path) -> tuple[zarr.Group, Path]:
    zarr_path = recording_dir / "zarr" / "rec_analysis.zarr"
    return zarr.open_group(str(zarr_path), mode="r+", use_consolidated=False), zarr_path


def test_import_writes_a_whole_recording_run_from_every_keyframe_when_there_are_few(
    tmp_path: Path, monkeypatch
) -> None:
    recording_dir = _recording(tmp_path, with_video=False)  # 12 declared keyframes
    _fake_video(monkeypatch)
    root, zarr_path = _open_for_import(recording_dir)

    result = stage.import_recording_background(root, recording_dir, zarr_path=zarr_path)

    assert result["status"] == "written" and result["keyframe_count"] == 12
    group = root["background_runs"][result["run_name"]]
    assert group.attrs["source_frame_indices"] == list(range(0, FRAMES, GOP))
    parameters = group.attrs["parameters"]
    assert parameters["window_first_frame"] is None and parameters["window_last_frame"] is None
    assert parameters["window_note"] == "whole recording (import default)"
    assert group["background_ds"].shape == (640, 640)
    assert resolve_latest_complete_run_name(root["background_runs"], legacy_default=False) == result["run_name"]

    again = stage.import_recording_background(root, recording_dir, zarr_path=zarr_path)
    assert again == {"status": "already_present", "run_name": result["run_name"]}
    assert len(list(root["background_runs"].group_keys())) == 1


def test_import_leaves_a_recording_without_a_full_frame_video_alone(tmp_path: Path) -> None:
    recording_dir = _recording(tmp_path, with_video=False)
    folder = recording_dir / "cams" / "acquisition" / "external_recorder"
    (folder / f"Cam{CAMERA}_external.mp4").unlink()
    root, zarr_path = _open_for_import(recording_dir)

    assert stage.import_recording_background(root, recording_dir, zarr_path=zarr_path) is None
    assert "background_runs" not in root


def test_import_records_a_refused_video_and_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    recording_dir = _recording(tmp_path, with_video=False)
    _fake_video(monkeypatch, pix_fmt="yuv420p")
    root, zarr_path = _open_for_import(recording_dir)

    result = stage.import_recording_background(root, recording_dir, zarr_path=zarr_path)

    assert result["status"] == "refused" and "not a full-range luma source" in result["detail"]
    assert "background_runs" not in root


def test_import_skips_a_recording_with_fewer_than_three_keyframes(tmp_path: Path, monkeypatch) -> None:
    recording_dir = _recording(tmp_path, with_video=False)
    folder = recording_dir / "cams" / "acquisition" / "external_recorder"
    (folder / f"Cam{CAMERA}_external_keyframes.json").write_text(
        json.dumps({"fps": 30, "total_frames": FRAMES, "keyframe_video_frame_indices": [0, 25]})
    )
    _fake_video(monkeypatch)
    root, zarr_path = _open_for_import(recording_dir)

    result = stage.import_recording_background(root, recording_dir, zarr_path=zarr_path)

    assert result == {"status": "skipped", "reason": "too_few_keyframes", "declared_keyframe_count": 2}
    assert "background_runs" not in root


# --- Seeking to each wanted keyframe (one input seek each) -------------------


def _gop_video(tmp_path: Path, *, bframes: int = 0) -> tuple[Path, list[int]]:
    """An MPEG-4 video with predicted frames between keyframes, and its keyframe indices."""

    video = tmp_path / f"gop_bf{bframes}.mp4"
    raw = b"".join(_frame(i).tobytes() for i in range(FRAMES))
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
            "-s", f"{SHAPE[1]}x{SHAPE[0]}", "-r", "30", "-i", "-",
            "-c:v", "mpeg4", "-q:v", "2", "-g", str(GOP), "-bf", str(bframes), "-pix_fmt", "yuv420p", str(video),
        ],
        input=raw,
        check=True,
    )
    flags = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,flags",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    pts = sorted((int(line.split(",")[0]), "K" in line.split(",")[1]) for line in flags)
    keyframes = [index for index, (_, key) in enumerate(pts) if key]
    assert len(pts) == FRAMES and 1 < len(keyframes) < FRAMES  # predicted frames exist
    return video, keyframes


def _streamed(video: Path, declared: list[int], wanted: list[int], monkeypatch) -> str:
    with monkeypatch.context() as patch:
        patch.setattr(stage, "video_track_sync_samples", lambda path: (_ for _ in ()).throw(ValueError("forced")))
        report: dict = {}
        _, digest = stage.decode_keyframes(video, declared_keyframes=declared, wanted=wanted, shape_hw=SHAPE, report=report)
    assert report["decoder"] == stage.STREAM_DECODER
    return digest


@needs_ffmpeg
def test_the_mp4_index_gives_each_keyframes_timestamp(tmp_path: Path) -> None:
    from fisheye.diagnostics.video.container import video_track_sync_samples

    video, keyframes = _gop_video(tmp_path)
    probed = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,flags",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    key_pts = sorted(int(line.split(",")[0]) for line in probed if "K" in line.split(",")[1])
    time_base = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=time_base",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    index = video_track_sync_samples(video)

    assert list(index.sync_sample_pts) == key_pts
    assert time_base == f"1/{index.timescale}"


@needs_ffmpeg
def test_seeking_decodes_the_same_pictures_as_streaming(tmp_path: Path, monkeypatch) -> None:
    video, keyframes = _gop_video(tmp_path)
    wanted = [keyframes[0], keyframes[len(keyframes) // 2], keyframes[-1]]
    report: dict = {}

    stack, digest = stage.decode_keyframes(
        video, declared_keyframes=keyframes, wanted=wanted, shape_hw=SHAPE, report=report
    )

    assert report == {"decoder": stage.SEEK_DECODER}
    assert digest == _streamed(video, keyframes, wanted, monkeypatch)
    for row, index in enumerate(wanted):
        assert abs(int(stack[row][40, 60]) - int(_frame(index)[40, 60])) <= 3


@needs_ffmpeg
def test_a_seek_that_decodes_another_frame_falls_back_to_streaming(tmp_path: Path, monkeypatch) -> None:
    """An index pointing between keyframes makes the seek land on a later one: refused, then streamed."""

    from fisheye.diagnostics.video import container

    video, keyframes = _gop_video(tmp_path)
    real = container.video_track_sync_samples(video)
    step = (real.sync_sample_pts[1] - real.sync_sample_pts[0]) // GOP
    shifted = container.VideoTrackSyncSamples(
        timescale=real.timescale, sync_sample_pts=tuple(pts + step for pts in real.sync_sample_pts)
    )
    monkeypatch.setattr(stage, "video_track_sync_samples", lambda path: shifted)
    wanted = [keyframes[1], keyframes[-1]]
    report: dict = {}

    _, digest = stage.decode_keyframes(video, declared_keyframes=keyframes, wanted=wanted, shape_hw=SHAPE, report=report)

    assert report["decoder"] == stage.STREAM_DECODER
    assert report["decoder_fallback_reason"].startswith("seek: seeking to pts")
    monkeypatch.undo()
    assert digest == _streamed(video, keyframes, wanted, monkeypatch)


@needs_ffmpeg
def test_a_video_with_composition_offsets_is_streamed(tmp_path: Path) -> None:
    video, keyframes = _gop_video(tmp_path, bframes=2)
    report: dict = {}

    stack, _ = stage.decode_keyframes(
        video, declared_keyframes=keyframes, wanted=keyframes[:3], shape_hw=SHAPE, report=report
    )

    assert report["decoder"] == stage.STREAM_DECODER
    # B-frames give the track an edit list and composition offsets; this stage streams such files.
    assert report["decoder_fallback_reason"].startswith("index: ")
    for row, index in enumerate(keyframes[:3]):
        assert abs(int(stack[row][40, 60]) - int(_frame(index)[40, 60])) <= 3


@needs_ffmpeg
def test_an_index_with_fewer_keyframes_than_declared_is_refused_without_decoding(
    tmp_path: Path, monkeypatch
) -> None:
    video, keyframes = _gop_video(tmp_path)
    declared = keyframes + [FRAMES + GOP * k for k in range(1, 4)]  # three keyframes the video lacks
    monkeypatch.setattr(stage, "_stream_keyframes", lambda *a, **k: pytest.fail("streamed"))
    monkeypatch.setattr(stage, "_decode_one_keyframe", lambda *a, **k: pytest.fail("seeked"))

    with pytest.raises(RuntimeError, match=rf"decoding stopped at keyframe {len(keyframes)} of {len(declared)} needed \(the MP4 index holds {len(keyframes)} "):
        stage.decode_keyframes(video, declared_keyframes=declared, wanted=[declared[-1]], shape_hw=SHAPE)


@needs_ffmpeg
def test_the_published_run_records_the_decoder_it_used(tmp_path: Path) -> None:
    recording_dir = _recording(tmp_path, with_video=True)

    result = stage.compute_recording(recording_dir, count=5)

    published = zarr.open_group(str(recording_dir / "zarr" / "rec_analysis.zarr"), mode="r", use_consolidated=True)
    source = published["background_runs"][result["run_name"]].attrs["video_keyframe_median"]
    assert source["decoder"] == stage.SEEK_DECODER
    assert "decoder_fallback_reason" not in source
    assert source["decoded_keyframes_sha256"] == result["decoded_keyframes_sha256"]
