"""Exact PyNvVideoCodec frame recovery from a preceding GOP keyframe."""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


# Identity of the one exact-seek decoder, for callers that record which code
# recovered their frames. Raise the version when the proof or the packet
# handling of ``decode_one_frame_from_preceding_keyframe`` changes.
EXACT_SEEK_DECODER_FUNCTION = (
    "fisheye.shared.pynvvc_exact_seek.decode_one_frame_from_preceding_keyframe"
)
EXACT_SEEK_DECODER_VERSION = 1
EXACT_SEEK_FRAME_PROOF = "demuxer_isSeekDone_exact_monotonic_pts_ordered_display_queue"
EXACT_SEEK_DEFAULT_MAX_PACKETS_PER_SEEK = 256
# How ``plan_container_verified_exact_seek`` and ``check_exact_seek_proof``
# tie a frame number to the frame sequential decoding would give it.
EXACT_SEEK_FRAME_INDEX_CHECK = (
    "mp4_stts_uniform_sample_delta_no_ctts_identity_edit_list_"
    "per_frame_keyframe_and_target_packet_pts_v1"
)


class ExactSeekError(RuntimeError):
    """The exact-seek decoder could not prove the requested frame."""


def decode_one_frame_from_preceding_keyframe(
    *,
    demuxer: Any,
    decoder: Any,
    target_frame_index: int,
    materialize_frame: Callable[[Any], np.ndarray],
    max_packets_per_seek: int = EXACT_SEEK_DEFAULT_MAX_PACKETS_PER_SEEK,
    flush_at_end_of_stream: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Seek to a GOP keyframe and prove the exact requested display frame.

    The proof relies on the demuxer's target relation, strictly increasing
    packet presentation timestamps, and an ordered pending-packet/display-frame
    queue.  This accounts for decoder startup latency without treating the first
    returned surface as the requested frame.

    A decoder that returns each frame some packets late cannot return the last
    frames of a video before the packets run out. By default that is refused.
    With ``flush_at_end_of_stream`` the empty end-of-stream packet is handed to
    the decoder once the target packet has been submitted, which is how a
    sequential read of the same demuxer obtains those frames; the proof then
    carries ``end_of_stream_flush``.
    """

    target = int(target_frame_index)
    if target < 0:
        raise ValueError("target_frame_index must be nonnegative")
    if int(max_packets_per_seek) <= 0:
        raise ValueError("max_packets_per_seek must be positive")

    seek_timestamp = int(demuxer.TimestampFromFrame(target))
    demuxer.Seek(seek_timestamp)
    keyframe_packet_pts: int | None = None
    previous_packet_pts: int | None = None
    target_packet_number: int | None = None
    pending: deque[tuple[int, int]] = deque()
    for packet_count in range(1, int(max_packets_per_seek) + 1):
        packet = demuxer.Demux()
        end_of_stream = int(packet.bsl) <= 0
        if end_of_stream:
            if not flush_at_end_of_stream or target_packet_number is None:
                raise ExactSeekError("PyNvVideoCodec seek reached an empty packet")
        else:
            packet_pts = int(packet.pts)
            if previous_packet_pts is not None and packet_pts <= previous_packet_pts:
                raise ExactSeekError(
                    "Exact-frame seek does not support reordered/nonmonotonic packet PTS"
                )
            previous_packet_pts = packet_pts
            if packet_count == 1:
                if int(packet.key) != 1:
                    raise ExactSeekError(
                        "PyNvVideoCodec seek did not land on a keyframe"
                    )
                keyframe_packet_pts = packet_pts
            relation = int(demuxer.isSeekDone(packet_pts, target))
            if relation not in {-1, 0, 1}:
                raise ExactSeekError(
                    f"PyNvVideoCodec returned invalid seek relation {relation}"
                )
            if relation == 0:
                if target_packet_number is not None:
                    raise ExactSeekError(
                        "PyNvVideoCodec reported the target packet twice"
                    )
                target_packet_number = packet_count
            elif relation > 0 and target_packet_number is None:
                raise ExactSeekError(
                    f"PyNvVideoCodec seek passed target frame {target}"
                )
            pending.append((relation, packet_pts))
        decoded = list(decoder.Decode(packet))
        if len(decoded) > len(pending):
            raise ExactSeekError(
                "PyNvVideoCodec produced more display frames than submitted packets"
            )
        for frame in decoded:
            output_relation, output_pts = pending.popleft()
            if output_relation == 0:
                if target_packet_number is None:
                    raise ExactSeekError("target display frame preceded its packet")
                submitted = packet_count - 1 if end_of_stream else packet_count
                proof = {
                    "target_frame_index": target,
                    "seek_timestamp": seek_timestamp,
                    "keyframe_packet_pts": keyframe_packet_pts,
                    "target_packet_pts": output_pts,
                    "target_packet_number": target_packet_number,
                    "packets_submitted_through_target_output": submitted,
                    "packets_after_target_for_decoder_latency": (
                        submitted - target_packet_number
                    ),
                    "exact_frame_proof": EXACT_SEEK_FRAME_PROOF,
                }
                if end_of_stream:
                    proof["end_of_stream_flush"] = True
                return materialize_frame(frame), proof
        if end_of_stream:
            raise ExactSeekError(
                "PyNvVideoCodec end-of-stream flush did not return the target frame"
            )
    raise ExactSeekError(
        f"PyNvVideoCodec seek exceeded {max_packets_per_seek} packets for frame {target}"
    )


class PynvvcExactSeekSource:
    """One opened video for exact single-frame decodes.

    The demuxer is opened once. Every requested frame gets a new decoder, so
    no surface held back by an earlier seek can be returned for a later one.
    """

    def __init__(
        self, video_path: Path, *, gpu_id: int = 0, nvc_module: Any = None
    ) -> None:
        if nvc_module is None:
            try:
                import PyNvVideoCodec as nvc_module  # type: ignore
            except Exception as exc:  # pragma: no cover - environment dependent
                raise RuntimeError(
                    f"PyNvVideoCodec import failed; cannot decode by exact seek: {exc}"
                ) from exc
        self.nvc = nvc_module
        self.gpu_id = int(gpu_id)
        self.demuxer = nvc_module.CreateDemuxer(filename=str(video_path))
        self.source_height = int(self.demuxer.Height())
        self.source_width = int(self.demuxer.Width())
        self.codec = str(self.demuxer.GetNvCodecId())
        self.frame_rate = float(self.demuxer.FrameRate())

    def decode_frame(
        self,
        target_frame_index: int,
        *,
        materialize_frame: Callable[[Any], Any],
        max_packets_per_seek: int = EXACT_SEEK_DEFAULT_MAX_PACKETS_PER_SEEK,
        flush_at_end_of_stream: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        """Decode one frame; ``materialize_frame`` must copy what it keeps."""

        decoder = self.nvc.CreateDecoder(
            gpuid=self.gpu_id,
            codec=self.demuxer.GetNvCodecId(),
            usedevicememory=True,
        )
        try:
            return decode_one_frame_from_preceding_keyframe(
                demuxer=self.demuxer,
                decoder=decoder,
                target_frame_index=int(target_frame_index),
                materialize_frame=materialize_frame,
                max_packets_per_seek=int(max_packets_per_seek),
                flush_at_end_of_stream=bool(flush_at_end_of_stream),
            )
        finally:
            del decoder

    def close(self) -> None:
        if hasattr(self, "demuxer"):
            del self.demuxer


@dataclass(frozen=True)
class ExactSeekFrameExpectation:
    """What the container index says an exact seek to one frame must report."""

    frame_index: int
    keyframe_index: int
    keyframe_pts: int
    target_pts: int
    target_packet_number: int


def plan_container_verified_exact_seek(
    *,
    frame_indices: Sequence[int],
    sync_sample_indices: Sequence[int],
    sample_count: int,
    uniform_sample_delta: int | None,
    max_packets_per_seek: int = EXACT_SEEK_DEFAULT_MAX_PACKETS_PER_SEEK,
) -> list[ExactSeekFrameExpectation]:
    """Say, from the container index alone, what each exact seek must find.

    The demuxer finds a frame by its presentation time. Sequential decoding
    numbers frames by their order. The two name the same frame only when the
    time of the k-th frame is ``k`` constant steps from zero, which the caller
    reads from the video's sample table (``uniform_sample_delta``; ``None``
    means the durations vary). ``sync_sample_indices`` are the 0-based frame
    numbers of the keyframes, strictly increasing.

    Raises ``ExactSeekError`` when a frame cannot be reached this way.
    """

    if uniform_sample_delta is None or int(uniform_sample_delta) <= 0:
        raise ExactSeekError(
            "frame durations are not constant from time zero (variable frame "
            "rate or a gap), so a frame number does not name the presentation "
            "time the seek would use"
        )
    delta = int(uniform_sample_delta)
    limit = int(max_packets_per_seek)
    keyframes = [int(value) for value in sync_sample_indices]
    expectations: list[ExactSeekFrameExpectation] = []
    for value in frame_indices:
        frame = int(value)
        if frame < 0 or frame >= int(sample_count):
            raise ExactSeekError(
                f"frame {frame} is outside the {int(sample_count)} frames the "
                "container index declares"
            )
        position = bisect_right(keyframes, frame)
        if position == 0:
            raise ExactSeekError(f"no keyframe at or before frame {frame}")
        keyframe = keyframes[position - 1]
        packet_number = frame - keyframe + 1
        if packet_number > limit:
            raise ExactSeekError(
                f"frame {frame} is {packet_number} packets from its keyframe "
                f"{keyframe}, more than the {limit}-packet limit of one seek"
            )
        expectations.append(
            ExactSeekFrameExpectation(
                frame_index=frame,
                keyframe_index=keyframe,
                keyframe_pts=keyframe * delta,
                target_pts=frame * delta,
                target_packet_number=packet_number,
            )
        )
    return expectations


def check_exact_seek_proof(
    expectation: ExactSeekFrameExpectation, proof: dict[str, Any]
) -> None:
    """Refuse a seek whose packets are not the ones the container index names."""

    observed = {
        "target_frame_index": proof.get("target_frame_index"),
        "keyframe_packet_pts": proof.get("keyframe_packet_pts"),
        "target_packet_pts": proof.get("target_packet_pts"),
        "target_packet_number": proof.get("target_packet_number"),
    }
    expected = {
        "target_frame_index": expectation.frame_index,
        "keyframe_packet_pts": expectation.keyframe_pts,
        "target_packet_pts": expectation.target_pts,
        "target_packet_number": expectation.target_packet_number,
    }
    if observed != expected:
        raise ExactSeekError(
            f"the seek to frame {expectation.frame_index} did not read the "
            "packets the container index names for that frame number "
            f"(expected {expected}, observed {observed})"
        )


__all__ = [
    "EXACT_SEEK_DECODER_FUNCTION",
    "EXACT_SEEK_DECODER_VERSION",
    "EXACT_SEEK_DEFAULT_MAX_PACKETS_PER_SEEK",
    "EXACT_SEEK_FRAME_INDEX_CHECK",
    "EXACT_SEEK_FRAME_PROOF",
    "ExactSeekError",
    "ExactSeekFrameExpectation",
    "PynvvcExactSeekSource",
    "check_exact_seek_proof",
    "decode_one_frame_from_preceding_keyframe",
    "plan_container_verified_exact_seek",
]
