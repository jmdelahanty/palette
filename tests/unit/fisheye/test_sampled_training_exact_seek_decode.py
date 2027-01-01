"""The sampled training base can reach its frames by exact seek.

CPU tests run the real importer, the real exact-seek function and the real MP4
index reader; only the PyNvVideoCodec module is a fake. The GPU test at the
end compares the two decode modes on a real video.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import zarr

from fisheye.diagnostics.video.container import video_track_sync_samples
from fisheye.shared import pynvvc_exact_seek as seek_mod
from fisheye.shared.pynvvc_exact_seek import (
    EXACT_SEEK_DECODER_FUNCTION,
    EXACT_SEEK_DECODER_VERSION,
    ExactSeekError,
    PynvvcExactSeekSource,
    decode_one_frame_from_preceding_keyframe,
    plan_container_verified_exact_seek,
)
from fisheye.training import training_base_publication as publication_mod
from fisheye.training.training_base_publication import validate_sampled_training_base
from fisheye.utils import import_sampled_training_pynvvc as import_mod
from fisheye.utils import publish_sampled_training_base as cli_mod
from fisheye.utils.import_sampled_training_pynvvc import (
    ExactSeekDecodeRefused,
    import_sampled_training_pynvvc,
)

HEIGHT, WIDTH = 4, 6
DELTA = 3000  # 30 fps at the 90 kHz timescale Orange's recorder writes
TIMESCALE = 90000
MOVIE_TIMESCALE = 1000


# --- a minimal MP4 index -------------------------------------------------------


def _atom(kind: bytes, payload: bytes = b"") -> bytes:
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def _table(entries: list[tuple[int, ...]]) -> bytes:
    body = b"".join(value.to_bytes(4, "big") for entry in entries for value in entry)
    return b"\x00" * 4 + len(entries).to_bytes(4, "big") + body


def _write_mp4_index(
    path: Path,
    *,
    stts: list[tuple[int, int]],
    keyframes: list[int] | None,
    ctts: bool = False,
    edit_media_time: int | None = None,
    edit_duration_ms: int | None = None,
    mvhd: bool = True,
    timescale: int = TIMESCALE,
) -> Path:
    """An MP4 holding only the index the reader uses (no sample data).

    ``stts`` is the list of (sample count, duration) runs; ``keyframes`` are
    0-based frame numbers, or None for a track without ``stss``. Giving
    ``edit_media_time`` or ``edit_duration_ms`` adds a one-entry edit list
    (the duration is in the movie timescale, milliseconds here).
    """

    stbl = _atom(b"stts", _table(stts))
    if keyframes is not None:
        stbl += _atom(b"stss", _table([(index + 1,) for index in keyframes]))
    if ctts:
        stbl += _atom(b"ctts", _table([(1, 0)]))
    mdia = (
        _atom(b"hdlr", b"\x00" * 8 + b"vide" + b"\x00" * 12)
        + _atom(b"mdhd", b"\x00" * 12 + timescale.to_bytes(4, "big") + b"\x00" * 8)
        + _atom(b"minf", _atom(b"stbl", stbl))
    )
    trak = _atom(b"mdia", mdia)
    if edit_media_time is not None or edit_duration_ms is not None:
        entry = (
            int(edit_duration_ms or 0).to_bytes(4, "big")
            + int(edit_media_time or 0).to_bytes(4, "big", signed=True)
            + b"\x00\x01\x00\x00"
        )
        elst = b"\x00" * 4 + (1).to_bytes(4, "big") + entry
        trak = _atom(b"edts", _atom(b"elst", elst)) + trak
    moov = _atom(b"trak", trak)
    if mvhd:
        moov = (
            _atom(b"mvhd", b"\x00" * 12 + MOVIE_TIMESCALE.to_bytes(4, "big") + b"\x00" * 8)
            + moov
        )
    path.write_bytes(_atom(b"ftyp", b"isom") + _atom(b"moov", moov))
    return path


# --- a fake PyNvVideoCodec ----------------------------------------------------


def _surface(frame_index: int) -> torch.Tensor:
    """The NV12 surface of one frame: a Y plane unique to the frame, then chroma."""

    rng = np.random.default_rng(1000 + frame_index)
    luma = rng.integers(0, 256, size=(HEIGHT, WIDTH), dtype=np.uint8)
    luma[0, 0] = frame_index % 256
    chroma = np.full((HEIGHT // 2, WIDTH), 128, dtype=np.uint8)
    return torch.from_numpy(np.concatenate([luma, chroma], axis=0))


class _DecodedFrame:
    """What the decoder returns: the surface, and the time the decoder gives it."""

    def __init__(self, frame_index: int, pts: Any) -> None:
        self.frame_index = frame_index
        self._tensor = _surface(frame_index)
        self._pts = pts

    def getPTS(self) -> Any:  # noqa: N802
        if isinstance(self._pts, Exception):
            raise self._pts
        return self._pts

    @property
    def timestamp(self) -> Any:
        return self._pts

    def __dlpack__(self, **kwargs: Any) -> Any:
        return self._tensor.__dlpack__()

    def __dlpack_device__(self) -> Any:
        return self._tensor.__dlpack_device__()


def _luma(frame: Any) -> np.ndarray:
    return torch.from_dlpack(frame).numpy()[:HEIGHT].copy()


class _Packet:
    def __init__(self, frame_index: int | None, pts: int = 0, key: bool = False) -> None:
        self.frame_index = frame_index
        self.pts = pts
        self.key = int(key)
        self.bsl = 0 if frame_index is None else 1


class _FakeNvc:
    """Behaves as PyNvVideoCodec 2.1.0's demuxer was measured to behave.

    ``TimestampFromFrame`` returns the frame number, ``Seek`` lands on the
    keyframe at or before it, ``isSeekDone`` compares a packet time with the
    frame number times the demuxer's own frame duration, and ``Demux`` returns
    an empty packet once the samples run out. The decoder returns each frame
    ``latency`` packets late and returns the rest for the empty packet; each
    returned frame reports its packet's presentation time from ``getPTS()``.

    Faults, each off by default:

    * ``withhold_first_picture``: the decoder never returns the picture of the
      first packet it is given (every later picture arrives one place early).
    * ``surface_pts``: what ``getPTS()`` gives instead of the packet time
      (``"none"``, ``"float"``, ``"zero"``, ``"raises"``), or ``"missing"`` for
      a surface with no ``getPTS`` at all.
    * ``seek_lands_after_keyframe``: ``Seek`` lands one packet past the keyframe.
    """

    def __init__(
        self,
        *,
        frame_count: int,
        keyframes: list[int],
        latency: int = 0,
        demuxer_delta: int = DELTA,
        packet_pts: list[int] | None = None,
        withhold_first_picture: bool = False,
        surface_pts: str = "packet",
        seek_lands_after_keyframe: bool = False,
    ) -> None:
        self.frame_count = frame_count
        self.keyframes = keyframes
        self.latency = latency
        self.withhold_first_picture = withhold_first_picture
        self.surface_pts = surface_pts
        self.seek_lands_after_keyframe = seek_lands_after_keyframe
        self.demuxer_delta = demuxer_delta
        self.packet_pts = packet_pts or [index * DELTA for index in range(frame_count)]
        self.decoders_created = 0
        self.packets_demuxed = 0

    def CreateDemuxer(self, *, filename: str) -> "_FakeDemuxer":  # noqa: N802
        return _FakeDemuxer(self)

    def CreateDecoder(self, *, gpuid: int, codec: Any, usedevicememory: bool) -> "_FakeDecoder":  # noqa: N802
        assert usedevicememory is True
        self.decoders_created += 1
        return _FakeDecoder(self)


class _FakeDemuxer:
    def __init__(self, nvc: _FakeNvc) -> None:
        self.nvc = nvc
        self.position = 0

    def Height(self) -> int:  # noqa: N802
        return HEIGHT

    def Width(self) -> int:  # noqa: N802
        return WIDTH

    def FrameRate(self) -> float:  # noqa: N802
        return 30.0

    def GetNvCodecId(self) -> str:  # noqa: N802
        return "hevc"

    def TimestampFromFrame(self, frame: int) -> int:  # noqa: N802
        return int(frame)

    def Seek(self, timestamp: int) -> None:  # noqa: N802
        wanted_pts = int(timestamp) * self.nvc.demuxer_delta
        at_or_before = [
            index for index in self.nvc.keyframes if self.nvc.packet_pts[index] <= wanted_pts
        ]
        self.position = at_or_before[-1] + int(self.nvc.seek_lands_after_keyframe)

    def Demux(self) -> _Packet:  # noqa: N802
        if self.position >= self.nvc.frame_count:
            return _Packet(None)
        index = self.position
        self.position += 1
        self.nvc.packets_demuxed += 1
        return _Packet(index, self.nvc.packet_pts[index], key=index in self.nvc.keyframes)

    def isSeekDone(self, pts: int, target: int) -> int:  # noqa: N802
        wanted = int(target) * self.nvc.demuxer_delta
        return (int(pts) > wanted) - (int(pts) < wanted)


class _FakeDecoder:
    def __init__(self, nvc: _FakeNvc) -> None:
        self.nvc = nvc
        self.held: list[_Packet] = []
        self.packets_seen = 0

    def _frame(self, packet: _Packet) -> Any:
        mode = self.nvc.surface_pts
        if mode == "missing":
            return _surface(int(packet.frame_index))
        pts: Any = {
            "packet": packet.pts,
            "none": None,
            "float": float(packet.pts),
            "zero": 0,
            "raises": RuntimeError("no timestamp for this surface"),
        }[mode]
        return _DecodedFrame(int(packet.frame_index), pts)

    def Decode(self, packet: _Packet) -> list[Any]:  # noqa: N802
        if packet.bsl == 0:
            out, self.held = self.held, []
            return [self._frame(item) for item in out]
        self.packets_seen += 1
        if self.nvc.withhold_first_picture and self.packets_seen == 1:
            return []
        self.held.append(packet)
        if len(self.held) > self.nvc.latency:
            return [self._frame(self.held.pop(0))]
        return []


class _SequentialReader:
    """The sequential reader over the same frames the fake demuxer holds."""

    frame_count = 60

    def __init__(self, video_path: Path, *, start_frame: int = 0, gpu_id: int = 0) -> None:
        assert start_frame == 0
        self.source_height = HEIGHT
        self.source_width = WIDTH

    def iter_frames(self):
        for index in range(self.frame_count):
            yield _surface(index)

    def close(self) -> None:
        pass


def _no_sequential_reader(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("exact_seek mode opened the sequential reader")


def _no_seek_source(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("the exact-seek source was opened")


FRAME_COUNT = 60
KEYFRAMES = [0, 25, 50]
# Keyframes, the frames either side of them, the first and the last frame.
SELECTED = [0, 1, 24, 25, 26, 37, 49, 50, 51, 58, 59]


def _config(tmp_path: Path) -> Path:
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  resolutions: both\n  batch_size: 3\n  downsampled:\n"
        "    size: [2, 3]\n    method: nearest\n    preserve_aspect: false\n",
        encoding="utf-8",
    )
    return config


def _video(tmp_path: Path, **index: Any) -> Path:
    index.setdefault("stts", [(FRAME_COUNT, DELTA)])
    index.setdefault("keyframes", KEYFRAMES)
    return _write_mp4_index(tmp_path / "Cam2010093_demo.mp4", **index)


def _import(
    tmp_path: Path,
    monkeypatch,
    *,
    decode_mode: str,
    nvc: _FakeNvc | None = None,
    video: Path | None = None,
    name: str = "training.zarr",
    frame_list: list[int] | None = None,
    **kwargs: Any,
):
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    if decode_mode == "exact_seek":
        kwargs.setdefault("reader_factory", _no_sequential_reader)
        if nvc is not None:
            kwargs.setdefault(
                "exact_seek_source_factory",
                lambda path, *, gpu_id: PynvvcExactSeekSource(
                    path, gpu_id=gpu_id, nvc_module=nvc
                ),
            )
    else:
        kwargs.setdefault("reader_factory", _SequentialReader)
        kwargs.setdefault("exact_seek_source_factory", _no_seek_source)
    return import_sampled_training_pynvvc(
        video_path=video or _video(tmp_path),
        zarr_path=tmp_path / name,
        source_frame_count=FRAME_COUNT,
        frame_list=frame_list or SELECTED,
        config_path=_config(tmp_path),
        require_cuda=False,
        decode_mode=decode_mode,
        **kwargs,
    )


def _raw(tmp_path: Path, name: str = "training.zarr"):
    return zarr.open_group(str(tmp_path / name), mode="r")["raw_video"]


NEW_ATTRS = {"decode_mode_requested", "decode_mode_effective", "exact_seek_decode"}
TIMING_ATTRS = {"import_timestamp", "import_duration_seconds"}


# --- the two modes store the same thing ---------------------------------------


@pytest.mark.parametrize("latency", [0, 2, 4])
def test_exact_seek_stores_the_pixels_and_frame_numbers_sequential_stores(
    tmp_path: Path, monkeypatch, latency: int
) -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=latency)
    video = _video(tmp_path)

    sequential = _import(
        tmp_path, monkeypatch, decode_mode="sequential", video=video, name="seq.zarr"
    )
    seek = _import(
        tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, video=video, name="seek.zarr"
    )

    assert sequential.decode_mode == "sequential" and seek.decode_mode == "exact_seek"
    assert seek.decode_backend == sequential.decode_backend == "pynvvc_luma"
    raw_seq, raw_seek = _raw(tmp_path, "seq.zarr"), _raw(tmp_path, "seek.zarr")
    assert raw_seek["original_frame_indices"][:].tolist() == SELECTED
    for name in ("original_frame_indices", "images_full", "images_ds"):
        assert raw_seek[name].dtype == raw_seq[name].dtype
        assert raw_seek[name].chunks == raw_seq[name].chunks
        np.testing.assert_array_equal(raw_seek[name][:], raw_seq[name][:])
        assert dict(raw_seek[name].attrs) == dict(raw_seq[name].attrs)
    # Row r is acquisition frame SELECTED[r]: the stored Y plane is that frame's.
    for row, frame_index in enumerate(SELECTED):
        np.testing.assert_array_equal(
            raw_seek["images_full"][row], _surface(frame_index).numpy()[:HEIGHT]
        )
    # Every attribute sequential mode writes is written unchanged; the only
    # additions are the decode-mode record.
    seq_attrs, seek_attrs = dict(raw_seq.attrs), dict(raw_seek.attrs)
    assert set(seek_attrs) - set(seq_attrs) == NEW_ATTRS
    assert set(seq_attrs) - set(seek_attrs) == set()
    for key in set(seq_attrs) - TIMING_ATTRS:
        assert seek_attrs[key] == seq_attrs[key], key
    assert seek_attrs["decode_backend"] == "pynvvc_luma"
    assert seek_attrs["import_method"] == "pynvvc_luma_sampled_training"
    root_seq = zarr.open_group(str(tmp_path / "seq.zarr"), mode="r")
    root_seek = zarr.open_group(str(tmp_path / "seek.zarr"), mode="r")
    assert {
        key: value for key, value in root_seek.attrs.items() if key != "created_at_utc"
    } == {key: value for key, value in root_seq.attrs.items() if key != "created_at_utc"}
    plan = {"source_frame_count": FRAME_COUNT, "frame_step": None, "skip_tail_frames": 0}
    validate_sampled_training_base(tmp_path / "seek.zarr", frame_list=SELECTED, **plan)


def test_exact_seek_records_the_mode_the_decoder_and_the_seek_facts(
    tmp_path: Path, monkeypatch
) -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=2)

    _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc)

    attrs = _raw(tmp_path).attrs
    assert attrs["decode_mode_requested"] == "exact_seek"
    assert attrs["decode_mode_effective"] == "exact_seek"
    record = attrs["exact_seek_decode"]
    # Frame 59 is the last frame and 58 the one before: with two packets of
    # decoder latency both need the end-of-stream flush. Frame 49 is 25
    # packets from keyframe 25 and needs two more for the latency.
    packets = {0: 3, 1: 4, 24: 27, 25: 3, 26: 4, 37: 15, 49: 27, 50: 3, 51: 4, 58: 10, 59: 10}
    assert record == {
        "schema_id": "palette.sampled_training_exact_seek_decode",
        "schema_version": 1,
        "decoder_function": EXACT_SEEK_DECODER_FUNCTION,
        "decoder_version": EXACT_SEEK_DECODER_VERSION,
        "exact_frame_proof": "demuxer_isSeekDone_exact_monotonic_pts_ordered_display_queue",
        "frame_index_check": seek_mod.EXACT_SEEK_FRAME_INDEX_CHECK,
        "returned_frame_pts_check": (
            "decoded_surface_getPTS_equals_its_queue_packet_pts_and_the_target_pts_v1"
        ),
        "decoder_per_frame": "new_decoder_for_every_frame",
        "max_packets_per_seek": 256,
        "decoder_latency_packets_reserved": 4,
        "seek_count": len(SELECTED),
        "packets_decoded_total": sum(packets.values()),
        "packets_decoded_max_for_one_frame": 27,
        "target_packet_number_max": 25,
        "decoder_latency_packets_max": 2,
        "end_of_stream_flush_count": 2,
        "container": {
            "timescale": TIMESCALE,
            "sample_delta": DELTA,
            "sample_count": FRAME_COUNT,
            "sync_sample_count": 3,
            "max_sync_sample_interval": 25,
        },
    }
    assert nvc.decoders_created == len(SELECTED)
    assert nvc.packets_demuxed == sum(packets.values())
    # The pixel contract is the sequential one, untouched.
    assert json.loads(attrs["pixel_contract"])["decode_backend"] == "pynvvc_luma"
    assert attrs["source_decode_surface"] == "nv12_y_plane_uint8"


def test_sequential_mode_records_nothing_new_and_reads_no_index(
    tmp_path: Path, monkeypatch
) -> None:
    def no_index(path: Path) -> Any:
        raise AssertionError("sequential mode read the MP4 index")

    monkeypatch.setattr(import_mod, "video_track_sync_samples", no_index)
    video = tmp_path / "Cam2010093_demo.mp4"
    video.write_bytes(b"placeholder")

    result = _import(tmp_path, monkeypatch, decode_mode="sequential", video=video)

    assert result.decode_mode == "sequential"
    assert NEW_ATTRS.isdisjoint(_raw(tmp_path).attrs)
    root = zarr.open_group(str(tmp_path / "training.zarr"), mode="r")
    assert not any("decode_mode" in key or "exact_seek" in key for key in root.attrs)


def test_a_fixed_step_base_can_be_decoded_by_exact_seek(tmp_path: Path, monkeypatch) -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=1)
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})

    import_sampled_training_pynvvc(
        video_path=_video(tmp_path),
        zarr_path=tmp_path / "training.zarr",
        source_frame_count=FRAME_COUNT,
        frame_step=7,
        skip_tail_frames=3,
        config_path=_config(tmp_path),
        require_cuda=False,
        decode_mode="exact_seek",
        reader_factory=_no_sequential_reader,
        exact_seek_source_factory=lambda path, *, gpu_id: PynvvcExactSeekSource(
            path, gpu_id=gpu_id, nvc_module=nvc
        ),
    )

    raw = _raw(tmp_path)
    expected = list(range(0, FRAME_COUNT - 3, 7))
    assert raw["original_frame_indices"][:].tolist() == expected
    assert raw["images_full"][:, 0, 0].tolist() == expected
    assert raw.attrs["frame_step"] == 7


# --- refusals, never a fallback -----------------------------------------------


def _assert_refused_before_any_decoder(tmp_path: Path, monkeypatch, video: Path, reason: str, **kwargs: Any) -> None:
    with pytest.raises(ExactSeekDecodeRefused) as raised:
        _import(
            tmp_path,
            monkeypatch,
            decode_mode="exact_seek",
            video=video,
            exact_seek_source_factory=_no_seek_source,
            **kwargs,
        )
    message = str(raised.value)
    assert reason in message
    assert video.name in message and str(video.resolve()) in message
    assert "exact_seek decode refused" in message
    assert "--decode-mode sequential" in message
    assert not list(tmp_path.glob("*.zarr*"))


@pytest.mark.parametrize(
    "index,reason",
    [
        # B-frames: presentation order differs from decode order.
        ({"ctts": True}, "composition offsets (ctts)"),
        # Variable frame rate: one frame lasts twice as long.
        (
            {"stts": [(30, DELTA), (1, 2 * DELTA), (29, DELTA)]},
            "frame durations are not constant from time zero",
        ),
        # The track starts late: the edit list shifts every presentation time.
        ({"edit_media_time": DELTA}, "non-identity edit list"),
        # The index holds fewer frames than the selection reaches.
        (
            {"stts": [(40, DELTA)], "keyframes": [0, 25]},
            "frame 49 is outside the 40 frames",
        ),
        # No keyframe before the first selected frame.
        ({"keyframes": [10, 25, 50]}, "no keyframe at or before frame 0"),
    ],
)
def test_a_video_whose_frame_numbers_cannot_be_proven_is_refused(
    tmp_path: Path, monkeypatch, index: dict[str, Any], reason: str
) -> None:
    _assert_refused_before_any_decoder(tmp_path, monkeypatch, _video(tmp_path, **index), reason)


def _import_long_gop(
    tmp_path: Path, monkeypatch, frame_list: list[int], *, nvc: _FakeNvc | None
) -> Path:
    """600 frames with keyframes only at 0 and 300."""

    video = _write_mp4_index(
        tmp_path / "Cam2010093_long_gop.mp4", stts=[(600, DELTA)], keyframes=[0, 300]
    )
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=tmp_path / "training.zarr",
        source_frame_count=600,
        frame_list=frame_list,
        config_path=_config(tmp_path),
        require_cuda=False,
        decode_mode="exact_seek",
        reader_factory=_no_sequential_reader,
        exact_seek_source_factory=(
            _no_seek_source
            if nvc is None
            else lambda path, *, gpu_id: PynvvcExactSeekSource(
                path, gpu_id=gpu_id, nvc_module=nvc
            )
        ),
    )
    return video


@pytest.mark.parametrize(
    "frame_list,refused_frame",
    [
        # 253 packets to the target and 4 reserved for decoder latency: 257.
        ([10, 252, 300], 252),
        # The case the review found refused only after three decoders had run.
        ([0, 10, 255], 255),
        ([10, 256, 300], 256),
    ],
)
def test_a_frame_too_far_from_its_keyframe_is_refused_before_any_decoder(
    tmp_path: Path, monkeypatch, frame_list: list[int], refused_frame: int
) -> None:
    with pytest.raises(ExactSeekDecodeRefused) as raised:
        _import_long_gop(tmp_path, monkeypatch, frame_list, nvc=None)

    message = str(raised.value)
    assert (
        f"frame {refused_frame} is {refused_frame + 1} packets from its keyframe 0; "
        "with 4 reserved for decoder latency that is more than the 256-packet "
        "limit of one seek"
    ) in message
    assert "Cam2010093_long_gop.mp4" in message and "--decode-mode sequential" in message
    assert not list(tmp_path.glob("*.zarr*"))


def test_the_farthest_plannable_frame_decodes_at_the_documented_latency(
    tmp_path: Path, monkeypatch
) -> None:
    """Frame 251 is 252 packets from its keyframe; four more make exactly 256."""

    nvc = _FakeNvc(frame_count=600, keyframes=[0, 300], latency=4)

    _import_long_gop(tmp_path, monkeypatch, [251, 551], nvc=nvc)

    raw = _raw(tmp_path)
    assert raw["original_frame_indices"][:].tolist() == [251, 551]
    np.testing.assert_array_equal(raw["images_full"][0], _surface(251).numpy()[:HEIGHT])
    np.testing.assert_array_equal(raw["images_full"][1], _surface(551).numpy()[:HEIGHT])
    record = raw.attrs["exact_seek_decode"]
    assert record["target_packet_number_max"] == 252
    assert record["packets_decoded_max_for_one_frame"] == 256
    assert record["decoder_latency_packets_max"] == 4
    assert record["decoder_latency_packets_reserved"] == 4


def test_a_decoder_that_holds_frames_longer_than_reserved_is_refused_at_decode(
    tmp_path: Path, monkeypatch
) -> None:
    """The plan reserves the documented 4; a decoder holding 5 meets the limit."""

    nvc = _FakeNvc(frame_count=600, keyframes=[0, 300], latency=5)

    with pytest.raises(ExactSeekDecodeRefused, match="exceeded 256 packets for frame 251"):
        _import_long_gop(tmp_path, monkeypatch, [10, 251], nvc=nvc)
    assert nvc.decoders_created == 2
    assert not list(tmp_path.glob("*.zarr*"))


def test_a_file_that_is_not_an_mp4_is_refused(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "Cam2010093_demo.mp4"
    video.write_bytes(b"not an mp4 container at all")

    _assert_refused_before_any_decoder(tmp_path, monkeypatch, video, "Cam2010093_demo.mp4")


def test_a_demuxer_that_maps_frame_numbers_to_other_packets_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    """The demuxer believes frames last twice as long as the index says."""

    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, demuxer_delta=2 * DELTA)

    with pytest.raises(ExactSeekDecodeRefused) as raised:
        _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, frame_list=[0, 3, 12])

    message = str(raised.value)
    assert "the seek to frame 3 did not read the packets the container index names" in message
    assert "--decode-mode sequential" in message
    assert not list(tmp_path.glob("*.zarr*"))


def test_reordered_packet_times_at_decode_are_refused(tmp_path: Path, monkeypatch) -> None:
    pts = [index * DELTA for index in range(FRAME_COUNT)]
    pts[27], pts[28] = pts[28], pts[27]
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, packet_pts=pts)

    with pytest.raises(ExactSeekDecodeRefused, match="reordered/nonmonotonic packet PTS") as raised:
        _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, frame_list=[5, 30])

    assert "--decode-mode sequential" in str(raised.value)
    assert not list(tmp_path.glob("*.zarr*"))


def test_decoder_latency_that_passes_the_packet_limit_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    video = _write_mp4_index(
        tmp_path / "Cam2010093_gop250.mp4", stts=[(600, DELTA)], keyframes=[0, 250, 500]
    )
    nvc = _FakeNvc(frame_count=600, keyframes=[0, 250, 500], latency=10)
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})

    with pytest.raises(ExactSeekDecodeRefused, match="exceeded 256 packets for frame 249"):
        import_sampled_training_pynvvc(
            video_path=video,
            zarr_path=tmp_path / "training.zarr",
            source_frame_count=600,
            frame_list=[249],
            config_path=_config(tmp_path),
            require_cuda=False,
            decode_mode="exact_seek",
            reader_factory=_no_sequential_reader,
            exact_seek_source_factory=lambda path, *, gpu_id: PynvvcExactSeekSource(
                path, gpu_id=gpu_id, nvc_module=nvc
            ),
        )
    assert not list(tmp_path.glob("*.zarr*"))


# --- the returned picture must say which frame it is ---------------------------


@pytest.mark.parametrize(
    "frame_list,latency",
    [
        # The review's case: "frame 26" was stored with frame 27's pixels.
        ([26, 30], 0),
        # The keyframe itself: its picture is the one withheld.
        ([25], 0),
        # A late frame with decoder latency.
        ([37], 2),
        # The last frames, which come out of the end-of-stream flush.
        ([58], 2),
        ([59], 2),
    ],
)
def test_a_decoder_that_withholds_a_picture_is_refused_not_stored_one_frame_off(
    tmp_path: Path, monkeypatch, frame_list: list[int], latency: int
) -> None:
    nvc = _FakeNvc(
        frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=latency, withhold_first_picture=True
    )

    # Without the returned-picture check the queue hands back a neighbour:
    # this is what the base step stored before the check existed, and what a
    # caller that does not ask for the check still gets.
    target = frame_list[0]
    if target != 59:
        frame, proof = _seek(nvc, target, flush_at_end_of_stream=True)
        np.testing.assert_array_equal(frame, _surface(target + 1).numpy()[:HEIGHT])
        assert proof["target_packet_pts"] == target * DELTA
        assert "returned_frame_pts" not in proof
    else:
        # The shifted queue runs out before it reaches the last frame.
        with pytest.raises(ExactSeekError, match="did not return the target frame"):
            _seek(nvc, target, flush_at_end_of_stream=True)

    with pytest.raises(ExactSeekDecodeRefused) as raised:
        _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, frame_list=frame_list)

    message = str(raised.value)
    assert "the decoder returned a picture timed" in message
    assert "where packet order expects the picture timed" in message
    assert f"so the picture for frame {target} cannot be told from a neighbour's" in message
    assert "--decode-mode sequential" in message
    assert not list(tmp_path.glob("*.zarr*"))


@pytest.mark.parametrize(
    "surface_pts,reason",
    [
        ("missing", "returned surface has no getPTS()"),
        ("none", "getPTS() gave None (NoneType), not an integer time"),
        ("float", "(float), not an integer time"),
        ("raises", "getPTS() failed: no timestamp for this surface"),
        ("zero", "the decoder returned a picture timed 0 where packet order expects"),
    ],
)
def test_a_decoder_that_gives_no_usable_picture_time_is_refused(
    tmp_path: Path, monkeypatch, surface_pts: str, reason: str
) -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, surface_pts=surface_pts)

    with pytest.raises(ExactSeekDecodeRefused) as raised:
        _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, frame_list=[26, 30])

    assert reason in str(raised.value)
    assert "--decode-mode sequential" in str(raised.value)
    assert not list(tmp_path.glob("*.zarr*"))
    # A caller that does not ask for the check is not affected by the decoder's times.
    frame, _ = _seek(nvc, 26)
    np.testing.assert_array_equal(frame, _surface(26).numpy()[:HEIGHT])


def test_a_source_that_does_not_check_the_picture_time_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    """The base step does not take a source's word: the proof must carry the check."""

    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES)

    class UncheckedSource(PynvvcExactSeekSource):
        def decode_frame(self, target_frame_index: int, **kwargs: Any) -> Any:
            assert kwargs["require_returned_frame_pts"] is True
            return super().decode_frame(
                target_frame_index, **{**kwargs, "require_returned_frame_pts": False}
            )

    with pytest.raises(ExactSeekDecodeRefused) as raised:
        _import(
            tmp_path,
            monkeypatch,
            decode_mode="exact_seek",
            frame_list=[26],
            exact_seek_source_factory=lambda path, *, gpu_id: UncheckedSource(
                path, gpu_id=gpu_id, nvc_module=nvc
            ),
        )

    assert "'returned_frame_pts': None" in str(raised.value)
    assert not list(tmp_path.glob("*.zarr*"))


def test_the_returned_picture_time_is_in_the_proof_only_when_required() -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=2)

    _, plain = _seek(nvc, 59, flush_at_end_of_stream=True)
    _, checked = _seek(nvc, 59, flush_at_end_of_stream=True, require_returned_frame_pts=True)

    assert "returned_frame_pts" not in plain and "returned_frame_pts_check" not in plain
    assert checked == {
        **plain,
        "returned_frame_pts": 59 * DELTA,
        "returned_frame_pts_check": seek_mod.EXACT_SEEK_RETURNED_FRAME_PTS_CHECK,
    }


def _expectation_and_proof() -> tuple[Any, dict[str, Any]]:
    (expectation,) = plan_container_verified_exact_seek(
        frame_indices=[30],
        sync_sample_indices=KEYFRAMES,
        sample_count=FRAME_COUNT,
        uniform_sample_delta=DELTA,
    )
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=1)
    _, proof = _seek(nvc, 30, require_returned_frame_pts=True)
    return expectation, proof


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_frame_index", 31),
        ("keyframe_packet_pts", 24 * DELTA),
        ("target_packet_pts", 31 * DELTA),
        ("target_packet_number", 7),
        ("returned_frame_pts", 31 * DELTA),
        ("returned_frame_pts", None),
        ("returned_frame_pts_check", "another_check"),
        ("returned_frame_pts_check", None),
    ],
)
def test_every_single_fact_of_a_seek_proof_is_held_to_the_index(field: str, value: Any) -> None:
    expectation, proof = _expectation_and_proof()
    seek_mod.check_exact_seek_proof(expectation, proof, require_returned_frame_pts=True)

    altered = {**proof, field: value}
    if value is None:
        del altered[field]
    with pytest.raises(ExactSeekError, match="did not read the packets the container index names"):
        seek_mod.check_exact_seek_proof(expectation, altered, require_returned_frame_pts=True)
    # Without the requirement the returned-picture facts are not looked at.
    if field.startswith("returned_frame_pts"):
        seek_mod.check_exact_seek_proof(expectation, altered)
    else:
        with pytest.raises(ExactSeekError):
            seek_mod.check_exact_seek_proof(expectation, altered)


def test_a_seek_that_does_not_land_on_a_keyframe_is_refused(tmp_path: Path, monkeypatch) -> None:
    nvc = _FakeNvc(
        frame_count=FRAME_COUNT, keyframes=KEYFRAMES, seek_lands_after_keyframe=True
    )

    with pytest.raises(ExactSeekDecodeRefused, match="seek did not land on a keyframe") as raised:
        _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, frame_list=[30])

    assert "--decode-mode sequential" in str(raised.value)
    assert not list(tmp_path.glob("*.zarr*"))


def test_a_seek_whose_packets_skip_the_target_time_is_refused(tmp_path: Path, monkeypatch) -> None:
    """No packet carries frame 30's time: the one in its place is a tick late."""

    pts = [index * DELTA for index in range(FRAME_COUNT)]
    pts[30] += 1
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, packet_pts=pts)

    with pytest.raises(ExactSeekDecodeRefused, match="seek passed target frame 30") as raised:
        _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, frame_list=[26, 30])

    assert "--decode-mode sequential" in str(raised.value)
    assert nvc.packets_demuxed == 2 + 6  # stopped at the packet that passed the target
    assert not list(tmp_path.glob("*.zarr*"))


# --- an edit list that trims the tail -----------------------------------------


def test_a_frame_trimmed_by_the_edit_list_is_refused_before_any_decoder(
    tmp_path: Path, monkeypatch
) -> None:
    """The edit presents the first second (30 frames) of a two-second track."""

    video = _video(tmp_path, edit_duration_ms=1000)
    assert video_track_sync_samples(video).edit_end_pts == 30 * DELTA

    _assert_refused_before_any_decoder(
        tmp_path,
        monkeypatch,
        video,
        "frame 37 (time 111000) is at or after the end of the track's edit list "
        "(time 90000): it is in the file but trimmed from the presentation",
    )


def test_frames_inside_a_trimming_edit_list_are_decoded(tmp_path: Path, monkeypatch) -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES)
    video = _video(tmp_path, edit_duration_ms=1000)

    _import(
        tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc, video=video, frame_list=[0, 26, 29]
    )

    assert _raw(tmp_path)["images_full"][:, 0, 0].tolist() == [0, 26, 29]


def test_an_edit_list_whose_end_cannot_be_read_presents_nothing(
    tmp_path: Path, monkeypatch
) -> None:
    video = _video(tmp_path, edit_duration_ms=2000, mvhd=False)
    assert video_track_sync_samples(video).edit_end_pts == 0

    _assert_refused_before_any_decoder(
        tmp_path, monkeypatch, video, "frame 0 (time 0) is at or after the end of the track's edit list"
    )


@pytest.mark.parametrize(
    "index,expected_end",
    [
        ({}, None),
        # ffmpeg writes the track length rounded up to a movie tick.
        ({"edit_duration_ms": 2000}, 60 * DELTA),
        ({"edit_duration_ms": 1000}, 30 * DELTA),
        ({"edit_duration_ms": 1}, 90),
        # 717 ms at 15360 ticks a second is 11013.12 ticks: rounded up, never down.
        ({"edit_duration_ms": 717, "timescale": 15360}, 11014),
        ({"edit_duration_ms": 0, "edit_media_time": 0}, 0),
    ],
)
def test_the_mp4_index_reports_where_an_identity_edit_ends_and_nothing_else_moves(
    tmp_path: Path, index: dict[str, Any], expected_end: int | None
) -> None:
    plain = video_track_sync_samples(_write_mp4_index(
        tmp_path / "plain.mp4",
        stts=[(FRAME_COUNT, DELTA)],
        keyframes=KEYFRAMES,
        timescale=index.get("timescale", TIMESCALE),
    ))
    edited = video_track_sync_samples(_write_mp4_index(
        tmp_path / "edited.mp4", stts=[(FRAME_COUNT, DELTA)], keyframes=KEYFRAMES, **index
    ))

    assert edited.edit_end_pts == expected_end
    # What the keyframe-background reader uses is the same with or without the edit.
    assert edited.timescale == plain.timescale
    assert edited.sync_sample_pts == plain.sync_sample_pts
    assert edited.sync_sample_indices == plain.sync_sample_indices
    assert (edited.sample_count, edited.uniform_sample_delta) == (FRAME_COUNT, DELTA)


@pytest.mark.parametrize("mode", ["auto", "seek", ""])
def test_an_unknown_decode_mode_is_refused_before_anything_opens(
    tmp_path: Path, monkeypatch, mode: str
) -> None:
    with pytest.raises(ValueError, match="decode_mode must be one of sequential, exact_seek"):
        _import(
            tmp_path,
            monkeypatch,
            decode_mode=mode,
            reader_factory=_no_sequential_reader,
            exact_seek_source_factory=_no_seek_source,
        )
    assert not list(tmp_path.glob("*.zarr*"))


# --- publication --------------------------------------------------------------


def _publish(
    tmp_path: Path, monkeypatch, *, video: Path | None = None, **kwargs: Any
) -> dict[str, Any]:
    """The real publisher over the real importer; only the decoders are fakes."""

    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=2)
    defaults = import_sampled_training_pynvvc.__kwdefaults__
    monkeypatch.setitem(defaults, "reader_factory", _SequentialReader)
    monkeypatch.setitem(
        defaults,
        "exact_seek_source_factory",
        lambda path, *, gpu_id: PynvvcExactSeekSource(path, gpu_id=gpu_id, nvc_module=nvc),
    )
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    scratch = tmp_path / "node" / "job"
    scratch.mkdir(parents=True)
    recording = tmp_path / "recording"
    recording.mkdir()
    frame_list = tmp_path / "frames.json"
    frame_list.write_text(
        json.dumps(
            {
                "schema_id": "palette.sampled_training_frame_list",
                "schema_version": 1,
                "source_frame_indices": SELECTED,
            }
        ),
        encoding="utf-8",
    )
    return publication_mod.publish_sampled_training_base(
        destination=tmp_path / "published" / "training.zarr",
        scratch_root=scratch,
        video_path=video or _video(tmp_path),
        source_frame_count=FRAME_COUNT,
        frame_step=None,
        frame_list_path=frame_list,
        skip_tail_frames=0,
        config_path=_config(tmp_path),
        camera_id=None,
        recording_dir=recording,
        h5_path=None,
        require_cuda=False,
        **kwargs,
    )


def test_publication_records_exact_seek_and_default_publication_does_not(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    default = _publish(tmp_path / "a", monkeypatch)
    seek = _publish(tmp_path / "b", monkeypatch, decode_mode="exact_seek")

    assert "decode_mode" not in default["import"]
    assert seek["import"]["decode_mode"] == "exact_seek"
    roots = {
        name: zarr.open_group(
            str(tmp_path / name / "published" / "training.zarr"),
            mode="r",
            use_consolidated=False,
        )
        for name in ("a", "b")
    }
    params = {
        name: root.attrs["sampled_training_base_publication"]["run_provenance"]["params"]
        for name, root in roots.items()
    }
    assert "decode_mode" not in params["a"]
    assert params["b"]["decode_mode"] == "exact_seek"
    # Apart from the mode, the two records hold the same parameters (the
    # config path differs only by this test's two directories).
    assert set(params["b"]) - set(params["a"]) == {"decode_mode"}
    for key in set(params["a"]) - {"config_path"}:
        assert params["b"][key] == params["a"][key], key
    assert NEW_ATTRS.isdisjoint(roots["a"]["raw_video"].attrs)
    assert roots["b"]["raw_video"].attrs["decode_mode_effective"] == "exact_seek"
    for name in ("images_full", "images_ds", "original_frame_indices"):
        np.testing.assert_array_equal(
            roots["a"]["raw_video"][name][:], roots["b"]["raw_video"][name][:]
        )


def test_publication_refuses_an_unknown_decode_mode_before_the_importer(
    tmp_path: Path, monkeypatch
) -> None:
    def unexpected_import(**kwargs: Any) -> Any:
        raise AssertionError("an unknown decode mode reached the importer")

    monkeypatch.setattr(publication_mod, "import_sampled_training_pynvvc", unexpected_import)
    with pytest.raises(ValueError, match="decode_mode must be one of"):
        _publish(tmp_path, monkeypatch, decode_mode="auto")


def test_publication_refuses_a_base_decoded_in_another_mode_than_requested(
    tmp_path: Path, monkeypatch
) -> None:
    """An importer that ignores the mode and decodes sequentially is not published."""

    real_import = import_sampled_training_pynvvc

    def sequential_whatever_was_asked(**kwargs: Any) -> Any:
        assert kwargs["decode_mode"] == "exact_seek"
        return real_import(**{**kwargs, "decode_mode": "sequential"})

    monkeypatch.setattr(
        publication_mod, "import_sampled_training_pynvvc", sequential_whatever_was_asked
    )
    with pytest.raises(
        RuntimeError, match="decoded in 'sequential' mode, not the requested 'exact_seek'"
    ):
        _publish(tmp_path, monkeypatch, decode_mode="exact_seek")
    assert not (tmp_path / "published").exists()
    assert not list((tmp_path / "node" / "job").iterdir())


def test_publication_refuses_a_video_exact_seek_cannot_read_and_publishes_nothing(
    tmp_path: Path, monkeypatch
) -> None:
    with pytest.raises(ExactSeekDecodeRefused, match="composition offsets"):
        _publish(
            tmp_path,
            monkeypatch,
            video=_video(tmp_path, ctts=True),
            decode_mode="exact_seek",
        )
    assert not (tmp_path / "published").exists()
    assert not list((tmp_path / "node" / "job").iterdir())


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"decode_mode_requested": "sequential"}, "must name the same known decode mode"),
        ({"decode_mode_effective": "auto", "decode_mode_requested": "auto"}, "known decode mode"),
        ({"exact_seek_decode": None}, "one seek per stored frame"),
        ({"exact_seek_decode": {"seek_count": 3}}, "one seek per stored frame"),
        ({"exact_seek_decode": {"schema_id": "other"}}, "one seek per stored frame"),
        (
            {"exact_seek_decode": {"returned_frame_pts_check": "not_checked"}},
            "must name the check that tied every returned picture to its frame",
        ),
    ],
)
def test_validation_holds_an_exact_seek_base_to_its_record(
    tmp_path: Path, monkeypatch, change: dict[str, Any], reason: str
) -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES)
    _import(tmp_path, monkeypatch, decode_mode="exact_seek", nvc=nvc)
    raw = zarr.open_group(str(tmp_path / "training.zarr"), mode="a")["raw_video"]
    for key, value in change.items():
        if value is None:
            del raw.attrs[key]
        elif isinstance(value, dict):
            raw.attrs[key] = {**raw.attrs[key], **value}
        else:
            raw.attrs[key] = value

    with pytest.raises(ValueError, match=reason):
        validate_sampled_training_base(
            tmp_path / "training.zarr",
            source_frame_count=FRAME_COUNT,
            frame_step=None,
            skip_tail_frames=0,
            frame_list=SELECTED,
        )


def test_validation_refuses_a_seek_record_on_a_sequential_base(tmp_path: Path, monkeypatch) -> None:
    _import(tmp_path, monkeypatch, decode_mode="sequential")
    raw = zarr.open_group(str(tmp_path / "training.zarr"), mode="a")["raw_video"]
    raw.attrs.update(
        {
            "decode_mode_requested": "sequential",
            "decode_mode_effective": "sequential",
            "exact_seek_decode": {"seek_count": len(SELECTED)},
        }
    )

    with pytest.raises(ValueError, match="only valid on a base decoded by exact seek"):
        validate_sampled_training_base(
            tmp_path / "training.zarr",
            source_frame_count=FRAME_COUNT,
            frame_step=None,
            skip_tail_frames=0,
            frame_list=SELECTED,
        )


def test_publisher_cli_decode_mode_is_explicit_and_defaults_to_sequential(tmp_path: Path) -> None:
    base = [
        "--destination", str(tmp_path / "out.zarr"),
        "--scratch-root", str(tmp_path),
        "--video-path", str(tmp_path / "video.mp4"),
        "--source-frame-count", "10",
        "--recording-dir", str(tmp_path),
        "--frame-step", "3",
    ]

    assert cli_mod._parse_args(base).decode_mode == "sequential"  # noqa: SLF001
    assert cli_mod._parse_args(base + ["--decode-mode", "exact_seek"]).decode_mode == "exact_seek"  # noqa: SLF001
    with pytest.raises(SystemExit):
        cli_mod._parse_args(base + ["--decode-mode", "auto"])  # noqa: SLF001


# --- the shared exact-seek owner ----------------------------------------------


def _seek(nvc: _FakeNvc, target: int, **kwargs: Any):
    return decode_one_frame_from_preceding_keyframe(
        demuxer=nvc.CreateDemuxer(filename="x"),
        decoder=nvc.CreateDecoder(gpuid=0, codec="hevc", usedevicememory=True),
        target_frame_index=target,
        materialize_frame=_luma,
        **kwargs,
    )


def test_the_last_frames_need_the_end_of_stream_flush_which_is_opt_in() -> None:
    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, latency=2)

    # Unchanged default: a frame the decoder still holds when packets run out is refused.
    with pytest.raises(RuntimeError, match="seek reached an empty packet"):
        _seek(nvc, 59)

    frame, proof = _seek(nvc, 59, flush_at_end_of_stream=True)
    np.testing.assert_array_equal(frame, _surface(59).numpy()[:HEIGHT])
    assert proof["end_of_stream_flush"] is True
    assert proof["target_packet_number"] == 10
    assert proof["packets_submitted_through_target_output"] == 10
    assert proof["packets_after_target_for_decoder_latency"] == 0

    # A frame returned before the packets run out carries no flush marker and
    # the proof it always carried.
    frame, proof = _seek(nvc, 30, flush_at_end_of_stream=True)
    np.testing.assert_array_equal(frame, _surface(30).numpy()[:HEIGHT])
    assert proof == {
        "target_frame_index": 30,
        "seek_timestamp": 30,
        "keyframe_packet_pts": 25 * DELTA,
        "target_packet_pts": 30 * DELTA,
        "target_packet_number": 6,
        "packets_submitted_through_target_output": 8,
        "packets_after_target_for_decoder_latency": 2,
        "exact_frame_proof": "demuxer_isSeekDone_exact_monotonic_pts_ordered_display_queue",
    }


def test_the_flush_never_stands_in_for_a_target_packet_that_was_not_read() -> None:
    """The demuxer runs out before the target: refused with or without the flush."""

    nvc = _FakeNvc(frame_count=FRAME_COUNT, keyframes=KEYFRAMES, demuxer_delta=2 * DELTA)

    with pytest.raises(ExactSeekError, match="seek reached an empty packet"):
        _seek(nvc, 40, flush_at_end_of_stream=True)


def test_exact_seek_errors_are_runtime_errors_for_existing_callers() -> None:
    assert issubclass(ExactSeekError, RuntimeError)


def test_the_plan_names_each_frames_keyframe_and_times() -> None:
    plan = plan_container_verified_exact_seek(
        frame_indices=[0, 24, 25, 59],
        sync_sample_indices=KEYFRAMES,
        sample_count=FRAME_COUNT,
        uniform_sample_delta=DELTA,
    )

    assert [
        (item.frame_index, item.keyframe_index, item.target_packet_number) for item in plan
    ] == [(0, 0, 1), (24, 0, 25), (25, 25, 1), (59, 50, 10)]
    assert [item.keyframe_pts for item in plan] == [0, 0, 25 * DELTA, 50 * DELTA]
    assert [item.target_pts for item in plan] == [0, 24 * DELTA, 25 * DELTA, 59 * DELTA]
    with pytest.raises(ExactSeekError, match="frame durations are not constant"):
        plan_container_verified_exact_seek(
            frame_indices=[0],
            sync_sample_indices=KEYFRAMES,
            sample_count=FRAME_COUNT,
            uniform_sample_delta=None,
        )


def _plan(frames: list[int], **kwargs: Any) -> list[Any]:
    kwargs.setdefault("uniform_sample_delta", DELTA)
    return plan_container_verified_exact_seek(
        frame_indices=frames,
        sync_sample_indices=KEYFRAMES,
        sample_count=FRAME_COUNT,
        **kwargs,
    )


def test_the_plan_packet_limit_counts_the_reserved_latency_and_is_inclusive() -> None:
    # Frame 4 is 5 packets from keyframe 0: exactly the limit, so it is planned.
    assert _plan([4], max_packets_per_seek=5)[0].target_packet_number == 5
    with pytest.raises(ExactSeekError, match="frame 5 is 6 packets from its keyframe 0; with 0"):
        _plan([5], max_packets_per_seek=5)
    # With two reserved, 3 + 2 is the limit and 4 + 2 is over it.
    assert _plan([2], max_packets_per_seek=5, reserved_latency_packets=2)
    with pytest.raises(ExactSeekError, match="frame 3 is 4 packets.*with 2 reserved"):
        _plan([3], max_packets_per_seek=5, reserved_latency_packets=2)
    for reserve in (-1, 5):
        with pytest.raises(ValueError, match="reserved_latency_packets"):
            _plan([0], max_packets_per_seek=5, reserved_latency_packets=reserve)


@pytest.mark.parametrize("delta", [0, -DELTA, None])
def test_the_plan_refuses_a_frame_duration_that_is_not_positive(delta: int | None) -> None:
    with pytest.raises(ExactSeekError, match="frame durations are not constant"):
        _plan([0], uniform_sample_delta=delta)


def test_the_plan_refuses_a_frame_at_or_after_the_end_of_the_presentation() -> None:
    assert _plan([29], presentation_end_pts=30 * DELTA)[0].target_pts == 29 * DELTA
    assert _plan([29], presentation_end_pts=29 * DELTA + 1)
    for end in (29 * DELTA, 29 * DELTA - 1, 0):
        with pytest.raises(ExactSeekError, match="frame 29 .* trimmed from the presentation"):
            _plan([29], presentation_end_pts=end)


@pytest.mark.parametrize(
    "stts,keyframes,expected_delta,expected_sync",
    [
        ([(60, DELTA)], [0, 25, 50], DELTA, (0, 25, 50)),
        # The last sample's own duration places no frame.
        ([(59, DELTA), (1, 7)], [0, 25, 50], DELTA, (0, 25, 50)),
        # Split into runs of the same duration.
        ([(20, DELTA), (40, DELTA)], [0], DELTA, (0,)),
        # A gap: frames after it are later than their number says.
        ([(30, DELTA), (1, 2 * DELTA), (29, DELTA)], [0, 25, 50], None, (0, 25, 50)),
        # No stss: every sample is a sync sample.
        ([(4, DELTA)], None, DELTA, (0, 1, 2, 3)),
    ],
)
def test_the_mp4_index_says_whether_frame_number_and_time_agree(
    tmp_path: Path,
    stts: list[tuple[int, int]],
    keyframes: list[int] | None,
    expected_delta: int | None,
    expected_sync: tuple[int, ...],
) -> None:
    index = video_track_sync_samples(
        _write_mp4_index(tmp_path / "index.mp4", stts=stts, keyframes=keyframes)
    )

    assert index.timescale == TIMESCALE
    assert index.sample_count == sum(count for count, _ in stts)
    assert index.uniform_sample_delta == expected_delta
    assert index.sync_sample_indices == expected_sync
    assert len(index.sync_sample_pts) == len(expected_sync)
    if expected_delta is not None:
        assert index.sync_sample_pts == tuple(i * expected_delta for i in expected_sync)


# --- the real demuxer (CPU), a fake decoder -----------------------------------


@pytest.mark.parametrize("latency", [0, 4])
def test_the_real_demuxer_reads_the_packets_the_index_names_for_every_frame(
    tmp_path: Path, latency: int
) -> None:
    """PyNvVideoCodec's demuxer needs no GPU, so its frame-number mapping is checked here.

    Every frame of a GOP-8 video is sought in increasing and then decreasing
    order (so seeks follow an end of stream), with a decoder that returns each
    frame ``latency`` packets late and the rest at end of stream.
    """

    nvc = pytest.importorskip("PyNvVideoCodec")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to synthesize the test video")
    video = tmp_path / "gop8.mp4"
    completed = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30", "-frames:v", "43",
            "-c:v", "mpeg4", "-q:v", "2", "-g", "8", "-bf", "0", "-pix_fmt", "yuv420p",
            str(video),
        ],
        check=False, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        pytest.skip(f"ffmpeg could not synthesize the test video: {completed.stderr[-200:]}")
    index = video_track_sync_samples(video)
    assert index.sample_count == 43 and index.sync_sample_indices == (0, 8, 16, 24, 32, 40)
    plan = plan_container_verified_exact_seek(
        frame_indices=range(index.sample_count),
        sync_sample_indices=index.sync_sample_indices,
        sample_count=index.sample_count,
        uniform_sample_delta=index.uniform_sample_delta,
    )

    class LatencyDecoder:
        """Returns the presentation time of each packet, ``latency`` packets late."""

        def __init__(self) -> None:
            self.held: list[int] = []

        def Decode(self, packet: Any) -> list[int]:  # noqa: N802
            if int(packet.bsl) <= 0:
                out, self.held = self.held, []
                return out
            self.held.append(int(packet.pts))
            return [self.held.pop(0)] if len(self.held) > latency else []

    demuxer = nvc.CreateDemuxer(filename=str(video))
    flushes = 0
    for expectation in plan + plan[::-1]:
        decoded_pts, proof = decode_one_frame_from_preceding_keyframe(
            demuxer=demuxer,
            decoder=LatencyDecoder(),
            target_frame_index=expectation.frame_index,
            materialize_frame=lambda frame: frame,
            flush_at_end_of_stream=True,
        )
        seek_mod.check_exact_seek_proof(expectation, proof)
        assert decoded_pts == expectation.target_pts
        flushes += bool(proof.get("end_of_stream_flush"))
    # Only the last ``latency`` frames need the flush, once in each direction.
    assert flushes == 2 * latency


# --- real NVDEC: the two modes agree byte for byte -----------------------------


GPU_GOP = 8
GPU_FRAMES = 43
GPU_SHAPE = (192, 256)


def _write_gop_video(tmp_path: Path) -> Path:
    """An HEVC (else H.264) video with predicted frames and no B-frames."""

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to synthesize the test video")
    height, width = GPU_SHAPE
    rng = np.random.default_rng(5)
    base = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    raw = tmp_path / "frames.yuv"
    with raw.open("wb") as handle:
        for index in range(GPU_FRAMES):
            # A different picture every frame, so a wrong frame cannot match.
            frame = np.roll(base, shift=(3 * index, 5 * index), axis=(0, 1)).copy()
            frame[:16, :16] = (index * 5) % 256
            handle.write(frame.tobytes())
            handle.write(np.full((height // 2, width // 2), 128, dtype=np.uint8).tobytes() * 2)
    video = tmp_path / "gop.mp4"
    head = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{width}x{height}", "-r", "30",
        "-i", str(raw), "-frames:v", str(GPU_FRAMES),
    ]
    tail = ["-pix_fmt", "yuv420p", str(video)]
    gop = str(GPU_GOP)
    encoders = (
        # The codec and GOP shape Orange's recorder writes: HEVC, no B-frames.
        ["-c:v", "hevc_nvenc", "-g", gop, "-bf", "0"],
        [
            "-c:v", "libx265", "-x265-params",
            f"keyint={gop}:min-keyint={gop}:bframes=0:scenecut=0:log-level=error",
        ],
        ["-c:v", "libx264", "-g", gop, "-keyint_min", gop, "-bf", "0", "-sc_threshold", "0"],
    )
    errors = []
    for encoder in encoders:
        completed = subprocess.run(
            head + encoder + tail, check=False, capture_output=True, text=True
        )
        if completed.returncode == 0:
            return video
        errors.append(completed.stderr.strip()[-200:])
    pytest.skip(f"ffmpeg could not synthesize a GOP test video: {errors}")


def _gpu_video_or_skip(tmp_path: Path) -> tuple[Path, Any]:
    """The synthetic GOP video and its index; skips when NVDEC cannot decode it."""

    video = _write_gop_video(tmp_path)
    index = video_track_sync_samples(video)
    keyframes = list(index.sync_sample_indices)
    assert index.sample_count == GPU_FRAMES and index.uniform_sample_delta
    # Predicted frames exist between keyframes.
    assert 2 < len(keyframes) < GPU_FRAMES and max(np.diff(keyframes)) > 1
    try:
        from fisheye.shared.pynvvc_luma_rgb import PynvvcLumaRgbReader

        probe = PynvvcLumaRgbReader(video, start_frame=0, gpu_id=0)
        next(probe.iter_frames())
        probe.close()
    except Exception as exc:
        pytest.skip(f"PyNvVideoCodec GPU reader is unavailable: {exc}")
    return video, index


def _describe(value: Any) -> str:
    return f"{value!r} ({type(value).__name__})"


def _real_decoder_picture_times(video: Path) -> list[tuple[int, Any]]:
    """Decode the whole video in order with the real decoder; print what each surface reports.

    Returns (packet time in submission order, the surface's ``getPTS()`` value)
    for every returned surface, the end-of-stream flush included. Everything is
    printed before any caller asserts, so a decoder whose surfaces carry no
    usable time still leaves a record of what it does give.
    """

    import PyNvVideoCodec as nvc

    demuxer = nvc.CreateDemuxer(filename=str(video))
    decoder = nvc.CreateDecoder(
        gpuid=0, codec=demuxer.GetNvCodecId(), usedevicememory=True
    )
    submitted: list[int] = []
    rows: list[tuple[int, Any]] = []
    for packet in demuxer:
        if int(packet.bsl) > 0:
            submitted.append(int(packet.pts))
        for surface in decoder.Decode(packet):
            try:
                pts: Any = surface.getPTS()
            except Exception as exc:  # the report must survive a broken accessor
                pts = f"getPTS raised {type(exc).__name__}: {exc}"
            try:
                timestamp: Any = surface.timestamp
            except Exception as exc:
                timestamp = f"timestamp raised {type(exc).__name__}: {exc}"
            row = len(rows)
            paired = submitted[row] if row < len(submitted) else None
            if row < 12 or row >= GPU_FRAMES - 4:
                print(
                    f"DECODER_SURFACE row={row} packets_submitted={len(submitted)} "
                    f"flush={int(packet.bsl) <= 0} packet_pts_in_order={paired} "
                    f"getPTS()={_describe(pts)} timestamp={_describe(timestamp)}"
                )
            rows.append((paired, pts))
    usable = len(rows) == GPU_FRAMES and all(
        isinstance(pts, int) and not isinstance(pts, bool) and pts == paired
        for paired, pts in rows
    )
    print(
        f"DECODER_SURFACE_SUMMARY surfaces={len(rows)} packets={len(submitted)} "
        f"getPTS_equals_packet_pts_for_every_surface={usable}"
    )
    return rows


@pytest.mark.gpu
def test_real_exact_seek_pixels_equal_real_sequential_pixels(tmp_path: Path, monkeypatch) -> None:
    """On real NVDEC the two modes store byte-equal pixels, each picture proven by its own time.

    This proves parity for one synthetic video only: 256 x 192, 43 frames,
    a keyframe every 8 frames, no B-frames.
    """

    video, index = _gpu_video_or_skip(tmp_path)
    keyframes = list(index.sync_sample_indices)
    delta = int(index.uniform_sample_delta)
    # Printed first: if the import below refuses because the decoder's surfaces
    # carry no usable time, this says what they do carry.
    _real_decoder_picture_times(video)

    last = GPU_FRAMES - 1
    selected = sorted(
        {0, 1, last - 1, last}
        | {frame for key in keyframes for frame in (key - 1, key, key + 1) if 0 <= frame <= last}
        | {keyframes[1] + GPU_GOP // 2}
    )
    assert keyframes[1] + 1 in selected and last in selected and last - 1 in selected
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  resolutions: both\n  downsampled:\n    size: [96, 128]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    for mode in ("sequential", "exact_seek"):
        # exact_seek refuses here, naming the reason, if any returned surface's
        # own time is not its frame's.
        import_sampled_training_pynvvc(
            video_path=video,
            zarr_path=tmp_path / f"{mode}.zarr",
            source_frame_count=GPU_FRAMES,
            frame_list=selected,
            config_path=config,
            decode_mode=mode,
        )

    sequential = zarr.open_group(str(tmp_path / "sequential.zarr"), mode="r")["raw_video"]
    seek = zarr.open_group(str(tmp_path / "exact_seek.zarr"), mode="r")["raw_video"]
    assert seek["original_frame_indices"][:].tolist() == selected
    for name in ("original_frame_indices", "images_full", "images_ds"):
        np.testing.assert_array_equal(seek[name][:], sequential[name][:])
    full = seek["images_full"][:]
    assert full.shape == (len(selected), *GPU_SHAPE)
    # The selected frames are all different pictures.
    assert len({frame.tobytes() for frame in full}) == len(selected)
    record = seek.attrs["exact_seek_decode"]
    print("exact_seek_decode", json.dumps(record, sort_keys=True))
    assert record["seek_count"] == len(selected)
    assert record["returned_frame_pts_check"] == seek_mod.EXACT_SEEK_RETURNED_FRAME_PTS_CHECK
    assert record["target_packet_number_max"] == max(
        frame - max(key for key in keyframes if key <= frame) + 1 for frame in selected
    )
    assert record["target_packet_number_max"] > 1
    assert record["container"]["sync_sample_count"] == len(keyframes)
    assert record["container"]["sample_delta"] == delta
    assert record["decoder_latency_packets_max"] <= record["decoder_latency_packets_reserved"]
    assert seek.attrs["decode_backend"] == sequential.attrs["decode_backend"] == "pynvvc_luma"
    assert NEW_ATTRS.isdisjoint(sequential.attrs)


@pytest.mark.gpu
def test_real_decoder_surfaces_report_the_time_of_their_own_frame(tmp_path: Path, monkeypatch) -> None:
    """On real NVDEC every returned surface's ``getPTS()`` is its frame's time.

    The base step's exact-seek mode relies on this to tell the picture of the
    requested frame from a neighbour's. Checked two ways: a plain in-order
    decode of the whole video, and an exact seek to every frame (keyframes,
    the frame after each keyframe, and the tail frames that come out of the
    end-of-stream flush). The decoder's raw answers are printed first.
    """

    del monkeypatch
    video, index = _gpu_video_or_skip(tmp_path)
    keyframes = list(index.sync_sample_indices)
    delta = int(index.uniform_sample_delta)

    rows = _real_decoder_picture_times(video)

    plan = plan_container_verified_exact_seek(
        frame_indices=range(GPU_FRAMES),
        sync_sample_indices=keyframes,
        sample_count=index.sample_count,
        uniform_sample_delta=delta,
        reserved_latency_packets=seek_mod.EXACT_SEEK_NATIVE_DECODER_LATENCY_PACKETS,
        presentation_end_pts=index.edit_end_pts,
    )
    source = PynvvcExactSeekSource(video, gpu_id=0)
    refusals: list[str] = []
    flushed: list[int] = []
    latencies: list[int] = []
    for expectation in plan:
        try:
            _, proof = source.decode_frame(
                expectation.frame_index,
                materialize_frame=lambda surface: None,
                flush_at_end_of_stream=True,
                require_returned_frame_pts=True,
            )
            seek_mod.check_exact_seek_proof(expectation, proof, require_returned_frame_pts=True)
        except ExactSeekError as exc:
            refusals.append(f"frame {expectation.frame_index}: {exc}")
            continue
        assert proof["returned_frame_pts"] == expectation.frame_index * delta
        latencies.append(int(proof["packets_after_target_for_decoder_latency"]))
        if proof.get("end_of_stream_flush"):
            flushed.append(expectation.frame_index)
    source.close()
    print(
        f"EXACT_SEEK_PICTURE_TIME frames={len(plan)} refused={len(refusals)} "
        f"flushed_frames={flushed} decoder_latency_packets_max={max(latencies, default=None)}"
    )
    for line in refusals[:8]:
        print("EXACT_SEEK_PICTURE_TIME_REFUSED", line)

    assert len(rows) == GPU_FRAMES
    for row, (packet_pts, surface_pts) in enumerate(rows):
        assert packet_pts == row * delta
        assert isinstance(surface_pts, int) and not isinstance(surface_pts, bool), (
            f"surface {row}: getPTS() gave {_describe(surface_pts)}"
        )
        assert surface_pts == packet_pts, (
            f"surface {row}: getPTS() gave {surface_pts}, its frame's time is {packet_pts}"
        )
    assert refusals == []
