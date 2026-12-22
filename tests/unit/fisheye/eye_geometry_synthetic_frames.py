"""Test helper: deterministic synthetic "crop videos" for the eye-geometry reader.

The eye-geometry pixel reader decodes acquisition crop videos with
``CropImageSource``'s PyNvVC reader in production.  Tests never decode: a
"video" here is a ``.npy`` file of ``uint8 [frames, H, W]`` luma frames at the
path the crop run records, and :class:`SyntheticLumaFrameReader` is injected
through ``acquisition_crop_reader_factory``.  Everything else (crop-run
member stat identity, frame indices, hybrid supplemental rows, padding,
digest scopes) goes through the production code.

The reader declares ``decode_backend`` (the injected-reader backend), so a
run read through it is never recorded as PyNvVC.  It is importable by name,
so spawned eye-geometry workers can open it.  :class:`CrashingLumaFrameReader`
kills (``os._exit``) or raises in a worker process at a frame named by
environment variables, to exercise worker failure.

``$RENDEZVOUS_DIR_ENV`` makes a test's claim "more than one process read
pixels" independent of scheduling: a reader opening its video registers its
process there and waits until a second process has registered (or a timeout),
so one fast worker cannot drain every digest scope before a slower worker has
started.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from fisheye.shared.eye_geometry_run_contract import DECODE_BACKEND_INJECTED_FRAME_READER

CRASH_FRAME_ENV = "PALETTE_TEST_EYE_GEOMETRY_CRASH_FRAME"
CRASH_VIDEO_ENV = "PALETTE_TEST_EYE_GEOMETRY_CRASH_VIDEO"
CRASH_MODE_ENV = "PALETTE_TEST_EYE_GEOMETRY_CRASH_MODE"
DRIVER_PID_ENV = "PALETTE_TEST_EYE_GEOMETRY_DRIVER_PID"
READ_LOG_ENV = "PALETTE_TEST_EYE_GEOMETRY_READ_LOG"
RENDEZVOUS_DIR_ENV = "PALETTE_TEST_EYE_GEOMETRY_RENDEZVOUS_DIR"
RENDEZVOUS_TIMEOUT_SECONDS = 120.0


def _wait_for_second_reader_process(directory: Path) -> None:
    """Register this process in ``directory`` and wait for a second one (bounded)."""

    (directory / str(os.getpid())).touch()
    deadline = time.monotonic() + RENDEZVOUS_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if sum(1 for _entry in directory.iterdir()) >= 2:
            return
        time.sleep(0.01)


def write_synthetic_video(path: Path, frames: np.ndarray | list[np.ndarray]) -> Path:
    """Write ``frames`` (uint8 ``[n, H, W]``) as a synthetic crop video at ``path``."""

    array = np.ascontiguousarray(np.stack(list(frames)) if isinstance(frames, list) else frames, dtype=np.uint8)
    if array.ndim != 3:
        raise ValueError("Synthetic video frames must be [n, H, W].")
    with Path(path).open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    return Path(path)


class SyntheticLumaFrameReader:
    """Sequential reader over a synthetic video: frame ``i`` is ``frames[i]`` as stored."""

    decode_backend = DECODE_BACKEND_INJECTED_FRAME_READER

    def __init__(self, video_path: str | Path) -> None:
        self.video_path = Path(video_path)
        self._frames: np.ndarray | None = None
        self.frames_decoded = 0

    def read_frame(self, frame_idx: int) -> np.ndarray:
        target = int(frame_idx)
        if target < 0:
            raise IndexError(f"Negative acquisition crop-video frame index: {target}")
        if self._frames is None:
            if not self.video_path.is_file():
                raise FileNotFoundError(f"Acquisition crop video not found: {self.video_path}")
            self._frames = np.load(self.video_path, mmap_mode="r", allow_pickle=False)
            rendezvous = os.environ.get(RENDEZVOUS_DIR_ENV)
            if rendezvous:
                _wait_for_second_reader_process(Path(rendezvous))
        if target >= self._frames.shape[0]:
            raise RuntimeError(f"Acquisition crop video ended before frame {target}: {self.video_path}")
        self.frames_decoded += 1
        log = os.environ.get(READ_LOG_ENV)
        if log:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"{os.getpid()} {self.video_path.name} {target}\n")
        return np.array(self._frames[target], dtype=np.uint8, copy=True)

    def close(self) -> None:
        self._frames = None


class CrashingLumaFrameReader(SyntheticLumaFrameReader):
    """Like :class:`SyntheticLumaFrameReader`, but fails in a worker process.

    At frame ``$CRASH_FRAME`` of the video named ``$CRASH_VIDEO``, in any
    process other than ``$DRIVER_PID``: ``$CRASH_MODE`` ``exit`` kills the
    process (``os._exit``), ``raise`` raises ``RuntimeError``, and
    ``cuda_unavailable`` raises ``RuntimeError`` with the text a decoder gives
    on a GPU in a non-shared compute mode (``CUDA_ERROR_DEVICE_UNAVAILABLE``).
    """

    def read_frame(self, frame_idx: int) -> np.ndarray:
        if (
            str(os.getpid()) != os.environ.get(DRIVER_PID_ENV)
            and self.video_path.name == os.environ.get(CRASH_VIDEO_ENV)
            and str(int(frame_idx)) == os.environ.get(CRASH_FRAME_ENV)
        ):
            if os.environ.get(CRASH_MODE_ENV) == "exit":
                os._exit(17)
            if os.environ.get(CRASH_MODE_ENV) == "cuda_unavailable":
                raise RuntimeError(
                    "Decoder creation failed: CUDA_ERROR_DEVICE_UNAVAILABLE "
                    "(CUDA-capable device(s) is/are busy or unavailable)"
                )
            raise RuntimeError(f"injected worker read failure at frame {frame_idx}")
        return super().read_frame(frame_idx)


class UndeclaredLumaFrameReader(SyntheticLumaFrameReader):
    """A factory that does not declare a decode backend (refused)."""

    decode_backend = None  # type: ignore[assignment]
